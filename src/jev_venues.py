"""Opt-in, race-scoped sources in addition to the nationwide pre-race pages."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import re
from statistics import median
import time
import unicodedata
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.jev_official import RaceContext, download_public, fetch_failure, mark_boats, official_lineup_names
from src.venue_strength import MEASUREMENTS


_PDF = {
    "01": "www.kiryu-kyotei.com/uploads/yosou_pdf/yosou_kiryu.pdf",
    "02": "www.boatrace-toda.jp/pdf/{day}_kenkyu.pdf?ver=1",
    "03": "boatrace-edogawa.com/uploads/yosoushi_pdf/{first:02}-{last:02}.pdf",
    "04": "www.heiwajima.gr.jp/asp/heiwajima/pdf_heiwajima/pdf/{day}.pdf",
    "07": "www.gamagori-kyotei.com/asp/gamagori/kyogi/kyogihtml/pdf_A4/pdf_A4{day}07.pdf",
    "11": "www.boatrace-biwako.jp/uploads/pdf/zyosou/yosou_{day}.pdf",
    "16": "www.kojimaboat.jp/asp/kojima/pdf_kojima/pdf/{day}.pdf",
    "17": "www.boatrace-miyajima.com/yosousi/publication.php?date={day}&mode=1&save=1",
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
    "21": "www.boatrace-ashiya.com/sp/index.php?page=yosou-yosou&race={race}&day={day}",
    "22": "www.boatrace-fukuoka.com/sp/?page=yosou-syussou&race={race}&run=0",
    "23": "www.boatrace-karatsu.jp/mobile/yosou/i_getsyussou.php?day={day}&race={race:02}",
}
LOCAL_VENUES = frozenset(_PDF) | frozenset(_HTML) | frozenset(MEASUREMENTS)
INDIVIDUAL_ONLY = {"21"}
_PDF_INDEX = {"06": "浜名湖", "08": "常滑", "10": "三国", "13": "尼崎", "14": "鳴門"}
_DOUBLE_ROWS = {"08", "20"}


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


def _prose(value, *, mechanical_ratings=False):
    text = " ".join(str(value or "").split())
    if not 3 <= len(text) <= 1200 or not re.search("[ぁ-んァ-ヶ一-龯]", _normalize(text)):
        return ""
    checked = _normalize(text)
    if mechanical_ratings:
        checked = re.sub(r"(伸び|出足|回り足|行き足)は?[◎○△]", "", checked)
    if re.search(r"未掲載|更新予定|準備中|取材中|お待ち|掲載予定|自信度|フォーカス|買い?目|払戻|レース結果|[◎○△▲]|[1-6][=-][1-6]", checked):
        return ""
    return text


def _outlook(text, names):
    return mark_boats(_prose(text), names)


def _same_names(actual, expected):
    return (len(actual) == len(expected) == 6
            and len(set(map(_compact, actual.values()))) == 6
            and all(_compact(name) and _compact(name) == _compact(expected.get(lane))
                    for lane, name in actual.items()))


def _program_name_matches(name, program_name):
    full, short = _compact(name), _compact(program_name)
    return bool(short) and (full == short or (len(short) == 4 and full.startswith(short)))


def _has_date(text, day, *, year=True):
    prefix = rf"(?<!\d){day.year}[年/.-]" if year else r"(?<!\d)"
    return re.search(prefix + rf"0?{day.month}[月/.-]0?{day.day}(?!\d)", _normalize(text)) is not None


def _kiryu_date(text, day):
    # The schedule lists every day of the meet, not just the date of this paper.
    for line in text.splitlines()[:5]:
        schedule = re.fullmatch(r"(\d{1,2}/\d{1,2}(?:・(?:\d{1,2}/)?\d{1,2})+)(初日|最終日|\d+日目)", _compact(line))
        if not schedule:
            continue
        dates = []
        for token in schedule[1].split("・"):
            if "/" in token:
                month, token = token.split("/")
            dates.append((int(month), int(token)))
        position = {"初日": 1, "最終日": len(dates)}.get(schedule[2])
        if position is None:
            position = int(schedule[2][:-2])
        return 1 <= position <= len(dates) and dates[position - 1] == (day.month, day.day)
    return False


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


def _ashiya(soup, day, race_no, expected, names):
    # The displayed date in the history table is often the previous day.
    # Parse only the active race tab in the returned markup, never execute JS.
    tabs = []
    for script in soup.find_all("script"):
        if "yosou_race_tab_list" in script.get_text():
            fragment = BeautifulSoup(script.get_text(), "html.parser")
            tabs.extend(fragment.select("a.tab_race.selected"))
    if len(tabs) != 1 or tabs[0].get("data-day") != day.strftime("%Y%m%d") or (
        tabs[0].get("data-race") != str(race_no) or tabs[0].get("data-req") != "syussou"
    ):
        return RaceContext(notices=["芦屋：対象日・レース番号を確認できません"])
    tables = [rows for rows in _html_tables(soup) if rows and "選手コメント" in rows[0]]
    if len(tables) != 1:
        return RaceContext()
    result = parse_venue_tables(tables, expected, names)
    sections = re.findall(r"記者予想[（(]前日[)）].*?コメント\s*(.{5,1200}?)\s*JLC", soup.get_text(" ", strip=True))
    if result.comments and sections and len(set(sections)) == 1:
        result.outlook = _outlook(sections[0], _html_names(soup, names))
    return result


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
    if venue == "21":
        if "次節開催まで" in text:
            return RaceContext(notices=["芦屋：次節待ちのため予想記事がありません"])
        return _ashiya(soup, day, race_no, expected, names)
    if venue in {"06", "22"}:
        if not _has_date(text, day, year=False):
            return RaceContext()
        result = parse_venue_tables(tables, expected, names)
        if venue == "06":
            return result
        forecasts = [rows[index + 1][0] for rows in tables for index, row in enumerate(rows[:-1])
                     if row and _compact(row[0]) == "予想コメント" and rows[index + 1]]
        if result.comments and len(forecasts) == 1:
            result.outlook = _outlook(forecasts[0], _html_names(soup, names))
        return result
    return RaceContext()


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


def _table_outlook(rows, names, venue=None):
    if venue in _DOUBLE_ROWS and len(rows) >= 2:
        # The second line of boat 6's statistics precedes a merged article cell.
        stats, article = rows[:2]
        if (len(stats) == len(article) >= 4 and not any(map(_compact, stats[2:4]))
                and _compact(article[1]) and sum(bool(_compact(cell)) for cell in article) == 1):
            return _outlook(article[1].replace("\n", ""), names)
    if venue == "16" and rows and len(rows[0]) > 11 and "3連単" in _compact(rows[0][6]):
        return _outlook(_normalize(rows[0][11]), names)
    if venue == "17" and len(rows) >= 4:
        # Only take the cell beside the vertical heading, never the adjacent results.
        column = _column(rows[0], "^展$")
        if (column is not None and column + 1 < len(rows[0])
                and all(column < len(row) and _compact(row[column]) == char
                        for row, char in zip(rows, "展開予想"))):
            return _outlook((rows[0][column + 1] or "").replace("\n", ""), names)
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


def _heiwajima_rows(rows):
    # Registration and name occupy separate lines. The short ratings are editorial.
    for index, header in enumerate(rows):
        if (len(header) != 14 or _compact(header[1]) != "枠" or "登番" not in _compact(header[2])
                or index + 14 > len(rows)):
            continue
        players = rows[index + 2:index + 14]
        if any(len(row) != 14 for row in players) or _compact(players[0][12]) != "寸評":
            continue
        table = [["枠", "登番", "選手名"]]
        for identity, details in zip(players[::2], players[1::2]):
            table.append([identity[1], details[2], identity[2]])
        table.append(["展望", _normalize(players[0][13])])
        yield table


def _hamanako_article(rows, names):
    if (len(rows) != 7 or any(len(row) < 4 for row in rows)
            or _compact(rows[0][1]) != "選手コメント"
            or any(_compact(row[2]) != str(lane) for lane, row in enumerate(rows[:6], 1))):
        return RaceContext()
    comments = {lane: _prose(row[3]) for lane, row in enumerate(rows[:6], 1)}
    return RaceContext({lane: text for lane, text in comments.items() if text}, _outlook(rows[6][1], names))


def _gamagori_article(rows, names):
    if (len(rows) < 7 or len(rows[0]) <= 12 or _compact(rows[0][0]) != "レース展望"
            or _compact(rows[0][10]) != "コメント"):
        return RaceContext()
    comments = {}
    for row in rows[1:]:
        if len(row) <= 12 or not _compact(row[10]):
            continue
        lane = len(comments) + 1
        surname = _compact(row[11])
        if (_compact(row[10]) != str(lane) or not surname
                or not _compact(names.get(lane)).startswith(surname)):
            return RaceContext()
        comments[lane] = _prose(row[12])
    if len(comments) != 6:
        return RaceContext()
    return RaceContext({lane: value for lane, value in comments.items() if value},
                       _outlook((rows[1][0] or "").replace("\n", ""), names))


def parse_venue_tables(tables, expected, names, *, separate_comments=False, venue=None):
    matches = []
    if venue == "04":
        tables = [table for rows in tables for table in _heiwajima_rows(rows)]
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
            if ((venue in _DOUBLE_ROWS or venue == "17") and block and schema[1] is not None
                    and max(schema[0], schema[1]) < len(row)
                    and not _compact(row[schema[0]]) and not _compact(row[schema[1]])
                    and (venue in _DOUBLE_ROWS or _compact(row[0]) == "締切")):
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
            comments = {}
            for number, cells in enumerate(block, 1):
                if column is None or column >= len(cells):
                    continue
                comment = cells[column] or ""
                if venue in _DOUBLE_ROWS or venue in {"16", "17"}:
                    comment = _normalize(comment.replace("\n", ""))
                comments[number] = _prose(comment, mechanical_ratings=venue in _DOUBLE_ROWS)
            roster = names.copy()
            name_col = schema[2]
            if name_col is not None:
                for number, cells in enumerate(block, 1):
                    if name_col >= len(cells):
                        continue
                    for part in str(cells[name_col]).splitlines():
                        if _compact(part) == _compact(names.get(number)) or (
                                schema[1] is not None and _program_name_matches(part, names.get(number))):
                            roster[number] = _normalize(part)
            article = RaceContext(comments={lane: value for lane, value in comments.items() if value},
                                  outlook=_table_outlook(rows[index + 1:index + 5], roster, venue))
            if venue == "06" and not article.comments:
                article = _hamanako_article(rows[index + 1:index + 8], roster)
            if venue == "07" and not article.comments:
                article = _gamagori_article(rows[index + 1:], roster)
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
                          r"[\d.]+\s+[\d.]+\s+[\d\sFL-]+([A-Zぁ-んァ-ヶ一-龯].*?)(?:\s+\d{1,2})?$", _normalize(line))
        if match:
            rows.append(list(match.groups()))
    return [rows]


def _paper_lines(text, venue):
    # pdfplumber may place the race title, closing time or adjacent tips inside the lineup.
    for raw in text.splitlines():
        line = re.sub(r"^\d{1,2}:\d{2}(?:\s+|$)", "", raw.strip())
        normalized = _normalize(line)
        if not normalized:
            continue
        if venue == "14":
            line = re.sub(r"^締切時刻\s*", "", line)
        elif venue != "06" and re.search(r" [AB][12] ", normalized):
            player = re.search(r"(?<!\d)[1-6] [◎○◯△▲×X ]*\d{4} ", normalized)
            if player:
                line = re.sub(r"^([1-6]) [◎○◯△▲×X ]*", r"\1 ", normalized[player.start():])
        yield line


def _tsu_lines(text):
    pattern = (r"(?m)^[◎○◯△▲×Ｘ ]*([1-6])\s*\n(\d{4})/[^/\n]+/\d+/([AB][12])\s*\n"
               r"([^\n]{2,20}?) (?:[FL]\d )?(\.\d{2} .+)$")
    return re.sub(pattern, r"\1 \2 \4 \3 \5", text)


def _paper_text(text, venue, expected, names):
    """Read a single consecutive six-boat block followed by a known paper layout."""
    if venue == "09":
        text = _tsu_lines(text)
    elif venue == "19":
        text = re.sub(r"(?m)^[◎○△×Ｘ ]*[1-6]\n\d{4}（[一-龯]{2,4}）\n[^\n]+ [AB][12](?: [FL]\d)?\n"
                      r"(?:[\d.]+\n){7}[\d.]+ .+$", lambda match: match[0].replace("\n", " "), text)
        text = re.sub(r"(\d{4})（[一-龯]{2,4}） ", r"\1 ", text)
    lines = list(_paper_lines(text, venue))
    normalized = list(map(_normalize, lines))
    # Hamanako prints registrations in lane order; Naruto prints only names.
    lane_field = r"(?:([1-6]) )?" if venue == "06" else r"([1-6]) "
    id_field = r"()" if venue == "14" else r"(\d{4}) "
    player = re.compile(r"^[◎○◯△▲×X ]*" + lane_field + id_field + r"(.{2,20}?) [AB][12] (.+)$")
    players = [player.match(line) for line in normalized]
    matches = []
    for start, first in enumerate(players):
        if not first or first[1] not in {None, "1"}:
            continue
        # Amagasaki prints the course diagram in the right margin next to boat 1.
        diagram = venue == "13" and start + 1 < len(lines) and re.fullmatch(r"[1-6]+/[1-6]+", normalized[start + 1])
        block = [first]
        end = start + 1
        while end < len(lines) and len(block) < 6 and end - start < 9:
            if players[end]:
                block.append(players[end])
            elif not (diagram and (end == start + 1 or re.fullmatch(r"[1-6 ,=-]+", normalized[end]))) and not (
                    venue in {"01", "11", "14"} and re.fullmatch(r"[一-龯ぁ-んァ-ヶA-Z0-9]{1,9}", normalized[end])):
                break
            end += 1
        if len(block) != 6 or any(not row or (row[1] and int(row[1]) != lane)
                                  or (row[2] and int(row[2]) != expected.get(lane))
                                  for lane, row in enumerate(block, 1)):
            continue
        roster = {lane: row[3] for lane, row in enumerate(block, 1)}
        if not _same_names(roster, names):
            # MBRACE abbreviates long names to four characters. Require all six IDs.
            if venue == "14" or (names and not all(
                    _program_name_matches(name, names.get(lane)) for lane, name in roster.items())):
                continue
        matches.append((end, block, roster, diagram))
    if len(matches) != 1:
        return RaceContext()
    end, block, roster, diagram = matches[0]
    following = normalized[end:end + 12]
    comments = {}
    if venue == "23":
        if len(following) < 10 or not re.fullmatch(r"[1-6]+/[1-6]+ \d+%", following[6]):
            return RaceContext()
        comments = {lane: _prose(line) for lane, line in enumerate(lines[end:end + 6], 1)}
        offset = 7
        while offset < len(following) and re.fullmatch(r"[1-6 、=−-]+", following[offset]):
            offset += 1
        if offset not in {9, 10}:
            return RaceContext()
    elif venue == "06":
        if (len(following) < 12 or following[6] != "進入予想 自信度" or following[8] != "フォーカス"
                or not re.fullmatch(r"[1-6]+/[1-6]+ \d+%", following[7])
                or not all(re.fullmatch(r"[1-6 =-]+", line) for line in following[9:11])):
            return RaceContext()
        comments = {lane: _prose(line) for lane, line in enumerate(lines[end:end + 6], 1)}
        offset = 11
    elif diagram:
        offset = 0
    else:
        if not following or not re.match(r"^[1-6]+/[1-6]+(?: |$)", following[0]):
            return RaceContext()
        offset = 1
        if venue == "09":
            if len(following) < 6 or not following[5].endswith("。"):
                return RaceContext()
            return RaceContext(outlook=_outlook("".join(lines[end + 1:end + 6]).replace(" ", ""), roster))
        if venue == "19":
            if len(following) < 6 or not all(re.fullmatch(r"[1-6 =-]+", line) for line in following[1:5]):
                return RaceContext()
            offset = 5
            for lane, row in enumerate(block, 1):
                comment = re.search(r"(?:[◎○△▲×] ){3}\S+ (.+?)(?: \d{1,2})?$", row[4])
                if comment:
                    comments[lane] = _prose(comment[1].replace(" ", ""))
        elif venue == "13":
            if len(following) < 5 or not all(re.fullmatch(r"[1-6 ,=-]+", line) for line in following[1:4]):
                return RaceContext()
            offset = 4
        elif venue == "14":
            for lane, row in enumerate(block, 1):
                comment = re.search(r"[◎○△▲×] [◎○△▲×] [0-9転妨沈落失FL-]+ (.+?)(?: \d{1,2})?$", row[4])
                if comment:
                    comments[lane] = _prose(comment[1])
        elif venue == "22":
            if len(following) < 3 or not following[2].startswith("自信度"):
                return RaceContext()
        elif "3連単" not in following[0]:
            return RaceContext()
    article = lines[end + offset:end + offset + 1]
    if venue == "23" and len(following) > offset + 1 and following[offset + 1].endswith("。"):
        article.append(lines[end + offset + 1])
    if venue == "05" and article and not article[0].endswith("。") and len(following) > 2:
        if following[2].endswith("。") and not players[end + 2]:
            article.append(lines[end + 2])
    if article and players[end + offset]:
        article = []
    return RaceContext({lane: value for lane, value in comments.items() if value},
                       _outlook("".join(article), roster))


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


def _tokoname_rows(page):
    """Recover player rows by position, independently of PDF text drawing order."""
    headings = page.search(r"選\s*手\s*コ\s*メ\s*ン\s*ト", y_tolerance=1)
    if not headings:
        return []
    registrations = page.search(r"(?<!\d)[0-9０-９]{4}(?!\d)", y_tolerance=1)
    verticals = [edge for edge in page.edges if edge["orientation"] == "v"]
    horizontals = [edge for edge in page.edges if edge["orientation"] == "h"]
    tables = []
    for index, heading in enumerate(headings):
        center = (heading["x0"] + heading["x1"]) / 2
        middle = (heading["top"] + heading["bottom"]) / 2
        stop = headings[index + 1]["top"] if index + 1 < len(headings) else page.height
        borders = [edge["x0"] for edge in verticals if edge["top"] <= middle <= edge["bottom"]]
        left = max((pos for pos in borders if pos < heading["x0"]), default=None)
        right = min((pos for pos in borders if pos > heading["x1"]), default=None)
        ids = sorted((item for item in registrations
                      if middle < item["top"] < stop and item["x1"] < page.width * .45
                      and 2000 <= int(item["text"]) < 6000),
                     key=lambda item: item["top"])
        if len(ids) < 6 or len(ids) % 6:
            continue
        boundaries = [edge["top"] for edge in horizontals if edge["x0"] < center < edge["x1"]]
        for offset in range(0, len(ids), 6):
            block = ids[offset:offset + 6]
            steps = [after["top"] - before["top"] for before, after in zip(block, block[1:])]
            height = median(steps)
            if min(steps) < .75 * height or max(steps) > 1.25 * height or height < 5:
                continue
            rows = [["枠", "登番", "選手コメント"]]
            for item in block:
                line = (item["top"] + item["bottom"]) / 2
                above = max((pos for pos in boundaries if middle < pos < line), default=None)
                below = min((pos for pos in boundaries if line < pos < stop), default=None)
                comment = ""
                if above is not None and below is not None and .7 * height < below - above < 1.3 * height:
                    if left is None or right is None or left < page.width * .4 or right - left > page.width * .55:
                        continue
                    area = page.crop((left, above, right, below))
                    comment = _compact(area.extract_text(x_tolerance=1, y_tolerance=1))
                    if not re.search("[ぁ-ん]", comment):
                        comment = ""
                rows.append(["", _normalize(item["text"]), comment])
            if len(rows) == 7:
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
            if "boatrace-karatsu.jp" in url:
                for left in (0, page.width / 2):
                    half = clean.crop((left, 0, left + page.width / 2, page.height))
                    pages.append(half.extract_text(use_text_flow=True) or "")
            elif "boatrace-tsu.com" in url or "boatrace-shimonoseki.jp" in url:
                pages.append(clean.extract_text(use_text_flow=True) or "")
            elif "boatrace-tokoname.jp" in url:
                tables.extend(_tokoname_rows(clean))
                pages.append(clean.extract_text(use_text_flow=True) or "")
            else:
                pages.append(clean.extract_text() or "")
            page.close()
    return tables, "\n\f\n".join(pages)


@lru_cache(maxsize=24)
def _html(url, bucket):
    data = download_public(url, 2)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp932")


@lru_cache(maxsize=12)
def _ashiya_table(day, race, referer, bucket):
    url = (f"https://www.boatrace-ashiya.com/sp/ajax/ajax_yosou.php?targetday={day:%Y%m%d}"
           f"&race={race}&req=syussou&run=0")
    return download_public(url, 2, referer, ajax=True).decode("utf-8-sig")


def _paper_url(base_url, bucket, context, venue):
    index_url = urljoin(base_url, "/modules/raceinfo/?page=index_pdf")
    label = _PDF_INDEX[venue] + "・予想紙一覧"
    context.checked[label] = index_url
    try:
        soup = BeautifulSoup(_html(index_url, bucket), "html.parser")
    except (ValueError, OSError) as exc:
        context.notices.append(label + "：" + fetch_failure(exc) + "。日付指定のPDFを確認します")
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
            article = re.split(r"記\s*者\s*印|選\s*手\s*コメント", forecast)[0].strip().splitlines()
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


def _tokoname_result(tables, text, expected, names, race_no):
    layout, ordinary = [], []
    for rows in tables:
        if rows and rows[0] == ["枠", "登番", "選手コメント"] and all(row[0] == "" for row in rows[1:]):
            layout.append(rows)
        else:
            ordinary.append(rows)
    ordered = [str(expected[lane]) for lane in range(1, 7)]
    lineups = [[row[1] for row in rows[1:]] for rows in layout]
    matching = [rows for rows, ids in zip(layout, lineups) if ids == ordered]
    result = parse_venue_tables(ordinary, expected, names, venue="08")
    if len(matching) == 1 and not result.comments:
        result.comments = parse_venue_tables(matching, expected, names).comments
    if not result.outlook or len(result.comments) < 6:
        fallback = _tokoname_text(text, expected, names)
        result.comments = {**fallback.comments, **result.comments}
        result.outlook = result.outlook or fallback.outlook
    if not result.comments and not result.outlook:
        best = max((sum(actual == target for actual, target in zip(ids, ordered))
                    for ids in lineups), default=0)
        result.notices.append(
            f"常滑{race_no}R：抽出表{len(ordinary)}件、位置から読めた6艇組"
            f"{sum(len(ids) == 6 for ids in lineups)}件、艇番順の登録番号一致は最大{best}/6艇。"
            + ("コメント欄・展望を確認できません。" if matching else "出走表と照合できません。")
        )
    return result


def _venue_pdf(url, day, venue, expected, names, race_no=None):
    if venue in {"02", "03"}:
        if not race_no:
            return RaceContext()
        from src.vertical_papers import read_article
        return read_article(url, day, venue, race_no, expected, names, _prose)
    tables, text = _pdf_data(url, int(time.time() // 1800))
    if venue == "01" and not _kiryu_date(text, day):
        return RaceContext()
    if venue == "10":
        result = parse_venue_tables(_mikuni_tables(text), expected, names)
        if result.comments:
            return result
    if venue == "08":
        return _tokoname_result(tables, text, expected, names, race_no)
    result = parse_venue_tables(tables, expected, names, separate_comments=venue == "07", venue=venue)
    if venue in {"01", "05", "06", "09", "11", "13", "14", "19", "22", "23"} and not result.outlook:
        articles = [_paper_text(page, venue, expected, names) for page in text.split("\f")]
        matches = [article for article in articles if article.outlook or article.comments]
        if len(matches) == 1:
            result.outlook = result.outlook or matches[0].outlook
            result.comments = result.comments or matches[0].comments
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
        if sources is _PDF and venue in _PDF_INDEX:
            url = _paper_url(url, bucket, context, venue)
        context.checked[label] = url
        try:
            if sources is _PDF:
                result = _venue_pdf(url, day, venue, expected, names, race_no)
            else:
                html = _html(url, bucket)
                if venue == "21" and "js-ajaxYosouTable" in html:
                    html = _ashiya_table(day, race_no, url, bucket)
                result = parse_venue_html(html, venue, day, race_no, expected, names)
            if venue in {"02", "03"} and use_forecast and not result.outlook and not result.notices:
                full = official_lineup_names(context, day, venue, race_no, expected)
                if len(full) == 6:
                    result = _venue_pdf(url, day, venue, expected, full, race_no)
            if venue in {"07", "12", "14"} and not result.comments and not result.outlook:
                # These papers lack registration numbers. Never rely on name prefixes alone.
                full = official_lineup_names(context, day, venue, race_no, expected)
                if len(full) == 6 and not _same_names(full, names):
                    if sources is _PDF:
                        result = _venue_pdf(url, day, venue, expected, full, race_no)
                    else:
                        result = parse_venue_html(html, venue, day, race_no, expected, full)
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
        context.notices.extend(result.notices)
        if label not in context.sources and not result.notices:
            reason = ("PDF取得済み。対象の6艇と記事を照合できません" if sources is _PDF
                      else "ページ取得済み。対象日・出走者・掲載記事を確認できません")
            context.notices.append(label + "：" + reason)
