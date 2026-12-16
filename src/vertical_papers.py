"""The two-race, vertical newspaper layout shared by Toda and Edogawa."""
from functools import lru_cache
from io import BytesIO
import re
import time
import unicodedata

from src.jev_official import RaceContext, download_public, mark_boats


@lru_cache(maxsize=8)
def _paper(url, bucket):
    data = download_public(url, 12)
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF")
    return data


def _vertical(chars, right, pitch):
    # Punctuation and small kana have an x offset within the same printed column.
    ordered = sorted(chars, key=lambda c: (round((right - c["x0"]) / pitch), c["top"]))
    text = unicodedata.normalize("NFKC", "".join(c["text"] for c in ordered))
    for cid, char in ((7891, "ー"), (7923, "っ"), (7933, "ッ"), (7935, "ュ")):
        text = text.replace(f"(cid:{cid})", char)
    return "" if "(cid:" in text else text


def _matches_date(header, day, toda):
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", header))
    if toda:
        return bool(re.search(rf"(?<!\d){day.year}年0?{day.month}月0?{day.day}日", text))
    weekday = "月火水木金土日"[day.weekday()]
    return bool(re.search(rf"(?<!\d)0?{day.month}月0?{day.day}日\({weekday}\)", text))


def parse_panel(chars, race, expected, names, toda, prose):
    # In the embedded font A..L are the large printed race numbers 1..12.
    anchors = [c for c in chars if c["text"] == chr(64 + race) and 38 < c["size"] < 41
               and c["top"] < 100]
    if len(anchors) != 1:
        return RaceContext(notices=["紙面のレース番号を特定できません"])
    x, y = anchors[0]["x0"], anchors[0]["top"]
    panel = [c for c in chars if -391 < c["x0"] - x < 30]
    # The ID is followed by the training class in a smaller font on the same line.
    ids = sorted((c for c in panel if -233 < c["x0"] - x < -35 and 24 < c["top"] - y < 27
                  and 7 < c["size"] < 8), key=lambda c: -c["x0"])
    if len(ids) != 24 or len(expected) != 6:
        return RaceContext(notices=["紙面の6艇の登録番号を読み取れません"])
    for lane in range(1, 7):
        group = ids[(lane - 1) * 4:lane * 4]
        if (abs(x - group[-1]["x0"] - (53 + (lane - 1) * 35.6)) > 2
                or "".join(c["text"] for c in reversed(group)) != str(expected.get(lane))):
            return RaceContext(notices=["紙面の出走者が番組表と一致しません"])
    comments = {}
    if toda:
        # Check the printed lane beside each comment; never treat results as comments.
        for lane in range(1, 7):
            right = x + 13.2 - (lane - 1) * 44.9
            markers = [c["text"] for c in panel if 8 < c["x0"] - right < 13
                       and 575 < c["top"] - y < 579 and c["size"] < 5]
            if markers != [str(lane)]:
                continue
            body = [c for c in panel if -24 < c["x0"] - right < 5 and 575 < c["top"] - y < 628]
            comment = prose(_vertical(body, right, 9.9))
            if comment:
                comments[lane] = comment
    body = [c for c in panel if -390 < c["x0"] - x < -242 and 151 < c["top"] - y < 202]
    article = _vertical(body, x - 248, 12.67)
    article = re.sub(r"(伸び|出足|回り足)◎", r"\1良好", article)
    return RaceContext(comments, mark_boats(prose(article), names))


def read_article(url, day, venue, race, expected, names, prose):
    import pdfplumber

    toda = venue == "02"
    index = (race - 1) // 2 if toda else 0
    with pdfplumber.open(BytesIO(_paper(url, int(time.time() // 1800)))) as doc:
        if not 0 <= index < len(doc.pages) <= 16:
            return RaceContext(notices=["対象レースの紙面がありません"])
        page = doc.pages[index]
        header = page.crop((0, 0, page.width, 84 if toda else 36)).extract_text() or ""
        if not _matches_date(header, day, toda):
            return RaceContext(notices=["予想紙の開催日が一致しません"])
        return parse_panel(page.dedupe_chars().chars, race, expected, names, toda, prose)
