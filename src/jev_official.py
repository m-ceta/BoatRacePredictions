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


def parse_pitreport(html, day, venue, race_no, expected):
    soup = BeautifulSoup(html, "html.parser")
    if not any(_matches(link, day, venue, race_no) and "".join(link.stripped_strings) == "出走表"
               for link in soup.select("a[href]")):
        return {}
    for table in soup.find_all("table"):
        if not any("ピットレポート" == re.sub(r"\s+", "", cell.get_text()) for cell in table.select("th, td")):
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
                        return {}
                    comment = _text(cells[index + 1].get_text(" "))
                    comment = re.sub(r"\(コメント自信度[^)]*\)", "", comment).strip()
                    comments[lane] = comment if 3 <= len(comment) <= 1200 and re.search("[ぁ-んァ-ヶ一-龯]", comment) else ""
                    break
        if comments.keys() == expected.keys():
            return {lane: text for lane, text in comments.items() if text}
    return {}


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


def _mark_boats(text, names):
    for lane, marker in enumerate("①②③④⑤⑥", 1):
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


def parse_recommended_outlook(html, day, venue, race_no, expected):
    soup = BeautifulSoup(html, "html.parser")
    names = _lineup_names(soup, day, venue, race_no, expected)
    if not names:
        return ""
    headings = [node for node in soup.find_all(string=re.compile(r"推奨\s*レース\s*展望"))
                if node.parent.name not in ("script", "style")]
    if len(headings) != 1:
        return ""
    matched = False
    for node in headings[0].next_elements:
        if isinstance(node, Tag):
            if node.name in ("h1", "h2", "h3", "h4", "footer", "table") and not node.find("a", href=re.compile("racelist")):
                break
            if node.name == "a" and "racelist" in node.get("href", ""):
                if matched or not _matches(node, day, venue, race_no):
                    break
                matched = True
        elif type(node) is NavigableString:
            text = node.strip()
            if re.search(r"熱戦\s*レース|レース\s*結果", text):
                break
            if matched and text and not node.find_parent(["a", "script", "style"]):
                if 5 <= len(text) <= 1600:
                    return _mark_boats(text, names)
    return ""


@lru_cache(maxsize=48)
def _official_html(url, minute):
    with requests.get(url, stream=True, timeout=(4, 8), allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > 2 * 1024 * 1024:
                raise ValueError("HTML too large")
        return data.decode("utf-8")


def supplement_official(context: RaceContext, day: date, venue: str, race_no: int, expected, use_forecast, use_comments):
    base = "https://www.boatrace.jp/owpc/pc/race/"
    query = f"hd={day:%Y%m%d}&jcd={venue}"
    if use_comments and not any(context.comments.values()):
        url = f"{base}pitreport?{query}&rno={race_no}"
        try:
            html = _official_html(url, int(time.time() // 60))
            context.comments = parse_pitreport(html, day, venue, race_no, expected)
            if context.comments:
                context.sources["ピットレポート"] = url
            else:
                context.notices.append("ピットレポート：未掲載または出走者を照合できません")
        except (requests.RequestException, ValueError):
            context.notices.append("ピットレポート：取得できません")
    if use_forecast and not context.outlook:
        url = f"{base}raceindex?{query}"
        try:
            html = _official_html(url, int(time.time() // 60))
            context.outlook = parse_recommended_outlook(html, day, venue, race_no, expected)
            if context.outlook:
                context.sources["推奨レース展望"] = url
            else:
                context.notices.append("推奨レース展望：対象外または対象艇を照合できません")
        except (requests.RequestException, ValueError):
            context.notices.append("推奨レース展望：取得できません")
