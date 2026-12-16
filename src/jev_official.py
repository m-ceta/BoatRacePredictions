"""Pre-race text from the nationwide BOAT RACE site."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
import re
import time
import unicodedata
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag
import requests


@dataclass
class RaceContext:
    comments: dict[int, str] = field(default_factory=dict)
    outlook: str = ""
    sources: dict[str, str] = field(default_factory=dict)
    checked: dict[str, str] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)


def _text(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _matches(link, day, venue, race_no):
    url = urlsplit(link.get("href", ""))
    query = parse_qs(url.query)
    return (
        url.path.split("/")[-1] == "racelist"
        and query.get("hd") == [day.strftime("%Y%m%d")]
        and query.get("jcd") == [venue]
        and query.get("rno") in ([str(race_no)], [f"{race_no:02}"])
    )


def parse_pitreport(html, day, venue, race_no, expected, notices=None):
    def missing(reason):
        if notices is not None:
            notices.append("ピットレポート：" + reason)
        return {}

    soup = BeautifulSoup(html, "html.parser")
    if not any(_matches(link, day, venue, race_no) and re.sub(r"\s+", "", link.get_text()) == "出走表"
               for link in soup.select("a[href]")):
        return missing("対象日・場・レースの出走表リンクを確認できません")
    notice = re.search(r"ピット[レリ]ポートは([^。]{1,32}?)が表示対象", _text(soup.get_text(" ")))
    for table in soup.find_all("table"):
        if not any(re.fullmatch(r"ピット[レリ]ポート", re.sub(r"\s+", "", cell.get_text()))
                   for cell in table.select("th, td")):
            continue
        comments = {}
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"], recursive=False)
            if not cells or not re.fullmatch("[1-6]", _text(cells[0].get_text())):
                continue
            lane = int(_text(cells[0].get_text()))
            for index, cell in enumerate(cells[1:-1], 1):
                registration = re.search(r"\b(\d{4})\s*/\s*[AB][12]", _text(cell.get_text(" ")))
                if registration:
                    if lane in comments or expected.get(lane) != int(registration[1]):
                        return missing(f"{lane}号艇の登録番号が不一致または重複")
                    comment = _text(cells[index + 1].get_text(" "))
                    comment = re.split(r"[【〖]取材者(?:の目|寸評)[】〗]", comment)[0]
                    comment = re.sub(r"\(コメント自信度[^)]*\)", "", comment).strip()
                    if re.search(r"表示対象|ピット[レリ]ポートは|掲載予定|更新予定|準備中|取材中", comment):
                        comment = ""
                    comments[lane] = comment if 3 <= len(comment) <= 1200 and re.search("[ぁ-んァ-ヶ一-龯]", comment) else ""
                    break
        if comments.keys() == expected.keys():
            available = {lane: text for lane, text in comments.items() if text}
            if available:
                return available
            if not notice:
                return missing("出走者6艇一致・コメント未掲載")
            break
        if not notice:
            return missing(f"出走者を照合できません（{len(comments)}/6艇）")
    if notice:
        races = re.findall(r"([0-9]{1,2})\s*R", notice[1])
        if races:
            return missing("掲載対象は" + "～".join(f"{number}R" for number in races))
    return missing("コメント表なし（対象外または未掲載）")


def _lineup_names(soup, day, venue, race_no, expected):
    for row in soup.select("table tr"):
        links = row.select("a[href]")
        if not any(_matches(link, day, venue, race_no) for link in links):
            continue
        names = {}
        for link in links:
            query = parse_qs(urlsplit(link["href"]).query)
            if "toban" not in query:
                continue
            lane = len(names) + 1
            if query["toban"] != [str(expected.get(lane))]:
                return {}
            names[lane] = _text(link.get_text(" "))
        if names.keys() == expected.keys():
            return names
    return {}


def mark_boats(text, names):
    for lane, marker in enumerate("①②③④⑤⑥", 1):
        text = re.sub(marker + r"(?=\s*(?:コース|着|番手))", str(lane), text)
        text = text.replace(marker, f"{lane}号艇")
    text = _text(text)
    aliases = {}
    for lane, name in names.items():
        full = name.replace(" ", "")
        aliases.setdefault(full, set()).add(lane)
        if " " in name:
            aliases.setdefault(name.split()[0], set()).add(lane)
    for alias in sorted(aliases, key=len, reverse=True):
        lanes = aliases[alias]
        if len(alias) < 2 or len(lanes) != 1:
            continue
        lane = next(iter(lanes))
        if any(alias in other.replace(" ", "") for number, other in names.items() if number != lane):
            continue
        text = re.sub(rf"(?<!号艇)(?<![一-龯]){re.escape(alias)}(?=[がはものにをと、。]|$)", f"{lane}号艇", text)
    return text if re.search("[1-6]号艇", text) else ""


def parse_recommended_outlook(html, day, venue, race_no, expected, notices=None):
    def missing(reason):
        if notices is not None:
            notices.append("推奨レース展望：" + reason)
        return ""

    soup = BeautifulSoup(html, "html.parser")
    headings = [node for node in soup.select("h1,h2,h3,h4,h5,h6")
                if "推奨レース展望" in re.sub(r"\s+", "", node.get_text())]
    if not headings:
        headings = [node for node in soup.find_all(string=re.compile(r"推奨\s*レース\s*展望"))
                    if node.parent.name not in ("script", "style")]
    if len(headings) != 1:
        return missing("展望の掲載を確認できません" if not headings else "見出しが複数あり特定できません")
    matched = False
    parts = []
    container = None
    for node in headings[0].next_elements:
        if isinstance(node, Tag):
            if node.name in ("h1", "h2", "h3", "h4", "h5", "h6", "footer", "table") and not node.find("a", href=re.compile("racelist")):
                break
            if node.name == "a" and "racelist" in node.get("href", ""):
                if matched:
                    break
                if not _matches(node, day, venue, race_no):
                    number = parse_qs(urlsplit(node["href"]).query).get("rno", [""])[0]
                    if number.isdigit() and _matches(node, day, venue, int(number)):
                        return missing(f"掲載対象は{int(number)}R（選択中は{race_no}R）")
                    return missing("開催日・場を照合できません")
                matched = True
        elif type(node) is NavigableString:
            text = node.strip()
            if re.search(r"熱戦\s*レース|レース\s*結果", text):
                break
            if matched and text and not node.find_parent(["a", "script", "style"]):
                if parts and node.find_parent(["p", "div", "dd"]) is not container:
                    break
                container = node.find_parent(["p", "div", "dd"])
                parts.append(text)
    if not matched:
        return missing("展望のレース番号を確認できません")
    names = _lineup_names(soup, day, venue, race_no, expected)
    if not names:
        return missing("出走者6艇の登録番号・艇番を照合できません")
    text = "".join(parts)
    if not 5 <= len(text) <= 1600:
        return missing("本文なし、または形式が異なります")
    return mark_boats(text, names) or missing("本文の選手名を艇番に対応できません")


def download_public(url, limit_mb, referer=None, *, ajax=False):
    headers = {"Accept-Language": "ja,en;q=0.8"}
    if referer:
        headers["Referer"] = referer
    if ajax:
        headers["X-Requested-With"] = "XMLHttpRequest"
    with requests.get(url, headers=headers, stream=True, timeout=(5, 12), allow_redirects=False) as response:
        if response.status_code != 200:
            raise requests.HTTPError(response=response)
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > limit_mb * 1024 * 1024:
                raise ValueError("Document too large")
        return bytes(data)


@lru_cache(maxsize=48)
def _official_html(url, minute):
    data = download_public(url, 2, "https://www.boatrace.jp/")
    try:
        html = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        html = data.decode("cp932")
    if re.search(r"<title[^>]*>\s*(?:システムエラー|BOAT RACE オフィシャルウェブサイト\s*</title>)", html):
        raise ValueError("official error page")
    return html


def fetch_failure(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, requests.Timeout):
        return "通信タイムアウト"
    if isinstance(exc, requests.exceptions.SSLError):
        return "SSL証明書の検証失敗"
    if isinstance(exc, requests.RequestException):
        return "接続失敗"
    return "公式エラー画面または未対応の形式"


def official_lineup_names(context, day, venue, race_no, expected):
    url = f"https://www.boatrace.jp/owpc/pc/race/raceindex?hd={day:%Y%m%d}&jcd={venue}"
    context.checked["全国公式・出走者照合"] = url
    try:
        html = _official_html(url, int(time.time() // 60))
    except (requests.RequestException, ValueError) as exc:
        context.notices.append("全国公式・出走者照合：" + fetch_failure(exc))
        return {}
    return _lineup_names(BeautifulSoup(html, "html.parser"), day, venue, race_no, expected)


def supplement_official(context: RaceContext, day: date, venue: str, race_no: int, expected, use_forecast, use_comments):
    base = "https://www.boatrace.jp/owpc/pc/race/"
    query = f"hd={day:%Y%m%d}&jcd={venue}"
    if use_comments and not any(context.comments.values()):
        url = f"{base}pitreport?{query}&rno={race_no}"
        context.checked["ピットレポート"] = url
        try:
            html = _official_html(url, int(time.time() // 60))
            context.comments = parse_pitreport(html, day, venue, race_no, expected, context.notices)
            if context.comments:
                context.sources["ピットレポート"] = url
        except (requests.RequestException, ValueError) as exc:
            context.notices.append("ピットレポート：" + fetch_failure(exc))
    if use_forecast and not context.outlook:
        url = f"{base}raceindex?{query}"
        context.checked["推奨レース展望"] = url
        try:
            html = _official_html(url, int(time.time() // 60))
            context.outlook = parse_recommended_outlook(html, day, venue, race_no, expected, context.notices)
            if context.outlook:
                context.sources["推奨レース展望"] = url
        except (requests.RequestException, ValueError) as exc:
            context.notices.append("推奨レース展望：" + fetch_failure(exc))
