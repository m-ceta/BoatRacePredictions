"""Opt-in, race-scoped sources in addition to the nationwide pre-race pages."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import re
import time
import unicodedata
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.jev_official import RaceContext, download_public, fetch_failure, mark_boats


_PDF = {
    "01": "www.kiryu-kyotei.com/uploads/yosou_pdf/yosou_kiryu.pdf",
    "02": "www.boatrace-toda.jp/pdf/{day}_kenkyu.pdf?ver=1",
    "03": "boatrace-edogawa.com/uploads/yosoushi_pdf/{first:02}-{last:02}.pdf",
    "04": "www.heiwajima.gr.jp/asp/heiwajima/pdf_heiwajima/pdf/{day}.pdf",
    "07": "www.gamagori-kyotei.com/asp/gamagori/kyogi/kyogihtml/pdf_A4/pdf_A4{day}07.pdf",
    "11": "www.boatrace-biwako.jp/uploads/pdf/zyosou/yosou_{day}.pdf",
    "16": "www.kojimaboat.jp/asp/kojima/pdf_kojima/pdf/{day}.pdf",
    "17": "www.boatrace-miyajima.com/yosousi/publication.php?date={day}&mode=1&save=1",
    "18": "nikkansports.raceyosou.jp/data/boatrace/tokuyama/tokuyamaSide-A4.pdf",
    "22": "www.boatrace-fukuoka.com/uploads/yosou_pdf/yosou_{day}.pdf",
    "23": "www.boatrace-karatsu.jp/uploads/yosou_pdf/yosou_{day}.pdf",
}
for _code, _domain in {
    "05": "boatrace-tamagawa.com", "06": "boatrace-hamanako.jp", "08": "boatrace-tokoname.jp",
    "09": "boatrace-tsu.com", "10": "boatrace-mikuni.jp", "13": "boatrace-amagasaki.jp",
    "14": "n14.jp", "19": "boatrace-shimonoseki.jp", "20": "wmb.jp",
}.items():
    _PDF[_code] = "www." + _domain + "/uploads/cdn/pdf/z_yosou/{day}.pdf"

_HTML = {
    "06": "www.boatrace-hamanako.jp/sp/?race={race}",
    "12": "www.boatrace-suminoe.jp/txt/yoso_mail.html",
    "21": "www.boatrace-ashiya.com/sp/index.php?page=yosou-yosou&race={race}",
    "22": "www.boatrace-fukuoka.com/sp/?page=yosou-syussou&race={race}&run=0",
    "23": "www.boatrace-karatsu.jp/mobile/yosou/i_getsyussou.php?day={day}&race={race:02}",
    "24": "omurakyotei.jp/yosou/syussou.php?day={day}&race={race:02}",
}
LOCAL_VENUES = frozenset(_PDF) | frozenset(_HTML)
INDIVIDUAL_ONLY = {"18", "24"}


def local_venue_codes(value):
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    codes = {str(item).strip().lower().zfill(2) for item in items}
    if "all" in codes:
        codes.update(LOCAL_VENUES - INDIVIDUAL_ONLY)
    return tuple(sorted(codes & LOCAL_VENUES))


def _normalize(value):
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split())


def _compact(value):
    return _normalize(value).replace(" ", "")


def _prose(value):
    text = " ".join(str(value or "").split())
    if not 3 <= len(text) <= 1200 or not re.search("[ぁ-んァ-ヶ一-龯]", _normalize(text)):
        return ""
    if re.search(r"未掲載|更新予定|準備中|取材中|お待ち|掲載予定|自信度|フォーカス|買い?目|払戻|レース結果|[◎○△▲]|[1-6][=-][1-6]", _normalize(text)):
        return ""
    return text


def _outlook(text, names):
    return mark_boats(_prose(text), names)


def _same_names(actual, expected):
    return (len(actual) == len(expected) == 6
            and len(set(map(_compact, actual.values()))) == 6
            and all(_compact(name) and _compact(name) == _compact(expected.get(lane))
                    for lane, name in actual.items()))


def _has_date(text, day, *, year=True):
    prefix = rf"(?<!\d){day.year}[年/.-]" if year else r"(?<!\d)"
    return re.search(prefix + rf"0?{day.month}[月/.-]0?{day.day}(?!\d)", _normalize(text)) is not None


def _suminoe(soup, day, race_no, names):
    if not soup.title or not _has_date(soup.title.get_text(), day):
        return RaceContext()
    parts = re.split(r"[【〖]\s*([0-9０-９]{1,2})\s*[RＲ]\s*[】〗]", soup.get_text(" "))
    blocks = [body for number, body in zip(parts[1::2], parts[2::2]) if int(number) == race_no]
    if len(blocks) != 1:
        return RaceContext()
    roster = re.findall(r"\[([1-6])\]\s*[◎○◯△▲×注]?\s*([^\[(]{2,20})\s*\([AB][12]/", _normalize(blocks[0]))
    actual = {int(lane): name.strip() for lane, name in roster}
    forecast = re.search(r"■\s*前日予想\s*([^■]+)■", blocks[0])
    if len(roster) == 6 and _same_names(actual, names) and forecast:
        return RaceContext(outlook=_outlook(forecast[1], actual))
    return RaceContext()


def _karatsu(text, day, race_no, expected):
    text = _normalize(text)
    if not _has_date(text, day) or not re.search(rf"(?<!\d)0?{race_no}R(?!\d)", text):
        return RaceContext()
    roster = re.findall(r"(?<!\d)([1-6])\s*[◎○◯△▲×注]?\s*(\d{4})\s*([^()]{2,20})\s*\([^()]*支部", text)
    if len(roster) != 6 or {int(lane): int(reg) for lane, reg, name in roster} != expected:
        return RaceContext()
    names = {int(lane): name.strip() for lane, reg, name in roster}
    section = text.partition("選手コメント")[2]
    comments = {}
    for lane, name in names.items():
        if sum(_compact(other) == _compact(name) for other in names.values()) != 1:
            continue
        pattern = r"・\s*" + r"\s*".join(map(re.escape, _compact(name)))
        matches = re.findall(pattern + r"\s*コメント\s*:\s*(.{1,1200}?)(?=モーター\s*\(|過去コメント|・[^・]{2,20}コメント\s*:|◆|$)", section)
        if len(matches) == 1 and _prose(matches[0]):
            comments[lane] = _prose(matches[0])
    forecast = re.search(r"\[予想コメント\]\s*(.*?)(?=自信度|\[進入予想\]|◆)", text)
    return RaceContext(comments=comments, outlook=_outlook(forecast[1], names) if forecast else "")


def _html_tables(soup):
    for table in soup.select("table"):
        rows = []
        for row in table.select("tr"):
            if row.find_parent("table") is table:
                rows.append([cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False)])
        yield rows


def _roster_matches(tables, expected):
    for rows in tables:
        pairs = []
        for row in rows:
            identity = re.match(r"^[◎○◯△▲×★\s]*([1-6])(?:号艇)?[◎○◯△▲×★\s]*(\d{4})(?!\d)", _compact(" ".join(row)))
            if identity:
                pairs.append((int(identity[1]), int(identity[2])))
        if len(pairs) == 6 and dict(pairs) == expected:
            return True
    return False


def parse_venue_html(html, venue, day, race_no, expected, names):
    soup = BeautifulSoup(html, "html.parser")
    if venue == "12":
        return _suminoe(soup, day, race_no, names)
    for image in soup.select("img[alt]"):
        image.replace_with(" " + image["alt"] + " ")
    text = soup.get_text(" ", strip=True)
    if venue == "23":
        return _karatsu(text, day, race_no, expected)
    tables = list(_html_tables(soup))
    if venue in {"06", "21", "22"}:
        if not _has_date(text, day, year=venue == "21"):
            return RaceContext()
        result = parse_venue_tables(tables, expected, names)
        if venue == "06":
            return result
        if venue == "22":
            forecasts = [rows[index + 1][0] for rows in tables for index, row in enumerate(rows[:-1])
                         if row and _compact(row[0]) == "予想コメント" and rows[index + 1]]
            if result.comments and len(forecasts) == 1:
                result.outlook = _outlook(forecasts[0], _html_names(soup, names))
            return result
        section = re.search(r"記者予想[（(]前日[)）].*?コメント\s*(.{5,1200}?)\s*JLC", text)
        if result.comments and section:
            result.outlook = _outlook(section[1], _html_names(soup, names))
        return result
    if venue != "24" or not _roster_matches(tables, expected):
        return RaceContext()
    forecast = re.search(r"予想コメント\s*(.{5,1200}?)進入予想", text)
    return RaceContext(outlook=_outlook(forecast[1], names) if forecast else "")


def _html_names(soup, names):
    aliases = names.copy()
    for part in soup.stripped_strings:
        name = _normalize(part)
        if len(name.split()) == 2:
            for lane, known in names.items():
                if _compact(name) == _compact(known):
                    aliases[lane] = name
    return aliases


def _column(header, pattern):
    positions = [index for index, value in enumerate(header) if re.search(pattern, _compact(value))]
    return positions[0] if len(positions) == 1 else None


def _identify(row, schema, expected, names):
    lane_col, id_col, name_col, _ = schema
    if lane_col >= len(row):
        return None
    lane_text = _compact(row[lane_col])
    if id_col is not None:
        if id_col >= len(row):
            return None
        ids = re.findall(r"(?<!\d)\d{4}(?!\d)", _normalize(row[id_col]))
        if len(ids) != 1:
            return None
        registration = int(ids[0])
        if not lane_text:
            return next((lane for lane, value in expected.items() if value == registration), None)
        if not re.fullmatch(r"[1-6](?:号艇)?", lane_text):
            return None
        lane = int(lane_text[0])
        return lane if expected[lane] == registration else None
    if name_col is None or name_col >= len(row) or not re.fullmatch("[1-6]", lane_text):
        return None
    lane = int(lane_text)
    name = _compact(row[name_col])
    if name and len(names) == 6 and len(set(map(_compact, names.values()))) == 6 and name == _compact(names[lane]):
        return lane
    return None


def _table_outlook(rows, names):
    pending = False
    for row in rows:
        fields = [cell for cell in row if _compact(cell)]
        if not fields:
            continue
        if pending:
            return _outlook(fields[0], names) if len(fields) == 1 else ""
        if _compact(fields[0]) in {"進入予想", "進入フォーカス", "フォーカス", "前日予想"}:
            continue
        label = r"^(?:展望|フォーカス展望|レース展望|予想コメント|展開予想|記者予想コメント|短評|コメント|記者メモ|現地記者[’']sメモ)"
        if re.fullmatch(label, _compact(fields[0])):
            if len(fields) == 1 or all("自信度" in field for field in fields[1:]):
                pending = True
                continue
            return _outlook(fields[1], names) if len(fields) == 2 else ""
        if len(fields) == 1 and re.match(label + r"[:：]", fields[0]):
            return _outlook(re.split("[:：]", fields[0], 1)[1], names)
        break
    return ""


def _separate_comments(rows, names):
    if len(names) != 6:
        return {}
    for index, header in enumerate(rows):
        column = _column(header, r"^(選手)?コメント$")
        lane_col = _column(header, r"^(枠|艇)(番|番号)?$")
        name_col = _column(header, r"^選手(名)?$")
        if None in (column, lane_col, name_col):
            continue
        comments = {}
        for row in rows[index + 1:]:
            if len(row) <= max(column, lane_col, name_col) or not _compact(row[lane_col]):
                continue
            lane = len(comments) + 1
            surname = _compact(row[name_col])
            possible = [number for number, name in names.items() if _compact(name).startswith(surname)]
            if _compact(row[lane_col]) != str(lane) or not surname or possible != [lane]:
                return {}
            comments[lane] = _prose(row[column])
            if lane == 6:
                return {number: text for number, text in comments.items() if text}
    return {}


def parse_venue_tables(tables, expected, names, *, separate_comments=False):
    matches = []
    for table_no, rows in enumerate(tables):
        schema = None
        block = []
        for index, row in enumerate(rows):
            lane_col = _column(row, r"^(枠|艇)(番|番号)?$")
            if lane_col is not None:
                schema = (lane_col, _column(row, r"登番|登録"), _column(row, r"選手名|レーサー名"),
                          _column(row, r"^選手(のコメント|コメント|談話|ひとこと)$"))
                block = []
                continue
            if schema is None or not any(_compact(cell) for cell in row):
                continue
            lane = _identify(row, schema, expected, names)
            if lane is None and len(row) == 1:
                continue
            if lane != len(block) + 1:
                block = []
                if lane != 1:
                    continue
            block.append(row)
            if len(block) != 6:
                continue
            column = schema[3]
            comments = {lane: _prose(cells[column]) for lane, cells in enumerate(block, 1)
                        if column is not None and column < len(cells)}
            roster = names.copy()
            name_col = schema[2]
            if name_col is not None:
                for number, cells in enumerate(block, 1):
                    if name_col >= len(cells):
                        continue
                    for part in str(cells[name_col]).splitlines():
                        if _compact(part) and _compact(part) == _compact(names.get(number)):
                            roster[number] = _normalize(part)
            article = RaceContext(comments={lane: value for lane, value in comments.items() if value},
                                  outlook=_table_outlook(rows[index + 1:index + 4], roster))
            if separate_comments and not article.comments:
                article.comments = _separate_comments(rows[index + 1:], roster)
                if not article.comments and table_no + 1 < len(tables):
                    article.comments = _separate_comments(tables[table_no + 1], roster)
            if article.comments or article.outlook:
                matches.append(article)
            block = []
    return matches[0] if len(matches) == 1 else RaceContext()


def _mikuni_tables(text):
    rows = [["枠", "登番", "選手コメント"]]
    for line in text.splitlines():
        match = re.search(r"(?:^|\s)([1-6])\s+(\d{4})\s+.{2,20}?\s+[AB][12]\s+"
                          r"[\d.]+\s+[\d.]+\s+[\d\sFL-]+([ぁ-んァ-ヶ一-龯].*?)(?:\s+\d{1,2})?$", _normalize(line))
        if match:
            rows.append(list(match.groups()))
    return [rows]


def _page_tables(page):
    tables = []
    header = None
    for rows in page.extract_tables():
        if not rows:
            continue
        if _column(rows[0], r"^(枠|艇)(番|番号)?$") is not None:
            header = rows[0]
        elif header and len(header) == len(rows[0]) and len(rows) >= 6:
            rows = [header, *rows]
        else:
            header = None
        tables.append(rows)
    return tables


@lru_cache(maxsize=12)
def _pdf_data(url, bucket):
    import pdfplumber

    data = download_public(url, 12)
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF")
    tables, pages = [], []
    with pdfplumber.open(BytesIO(data)) as document:
        if len(document.pages) > 16:
            raise ValueError("too many pages")
        for page in document.pages:
            clean = page.dedupe_chars()
            if "gamagori-kyotei" in url and page.width > page.height:
                for left in (0, page.width / 2):
                    tables.extend(_page_tables(clean.crop((left, 0, left + page.width / 2, page.height))))
            else:
                tables.extend(_page_tables(clean))
            pages.append(clean.extract_text(use_text_flow=True) if "boatrace-tokoname.jp" in url else clean.extract_text() or "")
            page.close()
    return tables, "\n".join(pages)


@lru_cache(maxsize=24)
def _html(url, bucket):
    data = download_public(url, 2)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp932")


def _tokoname_url(base_url, bucket, context):
    index_url = "https://www.boatrace-tokoname.jp/modules/raceinfo/?page=index_pdf"
    context.checked["常滑・予想紙一覧"] = index_url
    try:
        soup = BeautifulSoup(_html(index_url, bucket), "html.parser")
    except (ValueError, OSError) as exc:
        context.notices.append("常滑・予想紙一覧：" + fetch_failure(exc) + "。日付指定のPDFを確認します")
        return base_url
    for link in soup.select("a[href]"):
        target = urljoin(index_url, link["href"])
        if re.fullmatch(re.escape(base_url) + r"\?[pd]=\d{14}", target):
            return target
    return base_url


def _tokoname_text(text, expected, names):
    """Read the vertical text layout only when each registration starts a separate block."""
    lines = "\n".join(_normalize(line) for line in text.splitlines())
    starts = list(re.finditer(
        r"(?m)^[◎○◯△▲×★X ]*(?:([1-6]) +)?(\d{4}) *\([一-龯]{2,4}\)\s+([^\n]{2,18}?) +[AB][12] ", lines
    ))
    ordered = [expected[lane] for lane in range(1, 7)]
    matches = [index for index in range(len(starts) - 5)
               if [int(match[2]) for match in starts[index:index + 6]] == ordered]
    if len(matches) != 1:
        return RaceContext()
    start = matches[0]
    header = lines[:starts[start].start()].split("前日予想")[-1]
    if "選手コメント" not in _compact(header):
        return RaceContext()
    block = starts[start:start + 6]
    if any(entry[1] and int(entry[1]) != lane for lane, entry in enumerate(block, 1)):
        return RaceContext()
    roster = {lane: entry[3] for lane, entry in enumerate(block, 1)}
    if names and not _same_names(roster, names):
        return RaceContext()
    result = RaceContext()
    for lane, entry in enumerate(block, 1):
        stop = starts[start + lane].start() if start + lane < len(starts) else len(lines)
        body = lines[entry.end():stop]
        if lane == 6:
            body, delimiter, forecast = body.partition("前日予想")
            if not delimiter:
                continue
            article = forecast.split("記者印")[0].strip().splitlines()
            if article and re.search(r"[ぁ-ん]", article[-1]):
                result.outlook = _outlook(article[-1], roster)
            body = re.sub(r"(?m)^[1-6]{2,4}/[1-6]{2,4}\s*$", "", body)
        elif "前日予想" in body or "選手コメント" in body:
            return RaceContext()
        comment = re.sub(r"^[\d\s./FL×◎○△▲ー-]+", "", body)
        comment = re.sub(r"[\s\d×◎○△▲]+$", "", comment).replace("\n", "")
        if re.search("[ぁ-ん]", comment) and _prose(comment):
            result.comments[lane] = comment
    return result


def _omura_comments(html, expected):
    soup = BeautifulSoup(html, "html.parser")
    by_id = {registration: lane for lane, registration in expected.items()}
    names, comments = {}, {}
    for table in soup.find_all("table"):
        if "過去コメント" not in _compact(table.get_text()):
            continue
        for row in table.select("tr"):
            cells = row.find_all(["th", "td"], recursive=False)
            if len(cells) < 2:
                continue
            link = cells[0].find("a", href=True)
            registration = re.search(r"[?&]toban=(\d{4})(?:&|$)", link["href"]) if link else None
            if not registration or int(registration[1]) not in by_id:
                continue
            lane = by_id[int(registration[1])]
            if lane in names:
                return {}, {}
            names[lane] = _normalize(link.get_text())
            comment = _prose(cells[1].get_text(" ", strip=True))
            if comment:
                comments[lane] = comment
    return (comments, names) if len(names) == 6 else ({}, {})


def _venue_pdf(url, day, venue, expected, names):
    tables, text = _pdf_data(url, int(time.time() // 1800))
    if venue in {"01", "03", "18"} and not _has_date(text, day, year=False):
        return RaceContext()
    if venue == "10":
        result = parse_venue_tables(_mikuni_tables(text), expected, names)
        if result.comments:
            return result
    result = parse_venue_tables(tables, expected, names, separate_comments=venue in {"07", "18"})
    if venue == "08" and not result.comments and not result.outlook:
        return _tokoname_text(text, expected, names)
    return result


def supplement_venue(context, day, venue, race_no, expected, names, use_forecast, use_comments):
    first = race_no - (race_no - 1) % 2
    bucket = int(time.time() // 180)
    for sources, label in ((_HTML, "場別予想ページ"), (_PDF, "場別予想紙PDF")):
        if venue not in sources or (venue == "12" and not use_forecast):
            continue
        if (not use_comments or context.comments) and (not use_forecast or context.outlook):
            break
        url = "https://" + sources[venue].format(day=day.strftime("%Y%m%d"), race=race_no, first=first, last=first + 1)
        if venue == "08":
            url = _tokoname_url(url, bucket, context)
        context.checked[label] = url
        try:
            if sources is _PDF:
                result = _venue_pdf(url, day, venue, expected, names)
            else:
                html = _html(url, bucket)
                if venue == "24" and use_comments:
                    names = _supplement_omura(context, html, day, expected, names, bucket)
                result = parse_venue_html(html, venue, day, race_no, expected, names)
        except ModuleNotFoundError:
            context.notices.append(label + "：PDF抽出用の依存関係を確認してください（pdfplumber）")
            continue
        except Exception as exc:
            context.notices.append(label + "：" + fetch_failure(exc))
            continue
        if use_comments and result.comments and not context.comments:
            context.comments = result.comments
            context.sources[label] = url
        if use_forecast and result.outlook and not context.outlook:
            context.outlook = result.outlook
            context.sources[label] = url
        if label not in context.sources:
            reason = ("PDF取得済み。対象の6艇と記事を照合できません" if sources is _PDF
                      else "ページ取得済み。対象日・出走者・掲載記事を確認できません")
            context.notices.append(label + "：" + reason)


def _supplement_omura(context, html, day, expected, names, bucket):
    soup = BeautifulSoup(html, "html.parser")
    if not _roster_matches(_html_tables(soup), expected):
        return names
    url = "https://omurakyotei.jp/yosou/comment.php"
    label = "大村・選手コメント"
    context.checked[label] = url
    try:
        page = _html(url, bucket)
        if not _has_date(BeautifulSoup(page, "html.parser").get_text(" "), day, year=False):
            context.notices.append(label + "：対象日を確認できません")
            return names
        comments, roster = _omura_comments(page, expected)
        if comments:
            context.comments = comments
            context.sources[label] = url
            return roster
        context.notices.append(label + "：6艇のコメント欄を照合できません")
    except Exception as exc:
        context.notices.append(label + "：" + fetch_failure(exc))
    return names
