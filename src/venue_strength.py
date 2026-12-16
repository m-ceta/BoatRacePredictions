"""Race-local adjustments from official measurements, without sending text to Jev."""
from datetime import date, timedelta
from functools import lru_cache
import re
from statistics import median
import time
import unicodedata
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup

from src.jev_official import download_public


MEASUREMENTS = {
    "18": ("徳山・展示計測", "https://www.boatrace-tokuyama.jp/tenji-keisoku/sp/?day={day:%Y%m%d}&race={race:02}"),
    "24": ("大村・モーター台帳", "https://omurakyotei.jp/data/motor_daicho.php"),
}


@lru_cache(maxsize=16)
def _download(url, bucket):
    return download_public(url, 2).decode("utf-8-sig")


def _clip(value):
    return max(-1., min(1., value))


def _tokuyama(soup, day, race, racers, motors):
    active = soup.select(".btn_wrapper a.on[href]")
    if len(active) != 1:
        raise ValueError("missing race")
    query = parse_qs(urlsplit(active[0]["href"]).query)
    if query.get("day") != [day.strftime("%Y%m%d")] or query.get("race") != [f"{race:02}"]:
        raise ValueError("different race")
    times = {}
    for lane, racer in racers.items():
        ids = soup.select(f"tr.dcol{lane} .toban")
        rows = soup.select(f"tbody > tr.dcol{lane} > td.cel7 .top")
        if len(ids) != 1 or len(rows) != 1 or int(ids[0].text) != racer or int(rows[0].text) != motors[lane]:
            raise ValueError("different lineup")
        row = rows[0].find_parent("tr")
        headers = [cell.get_text(strip=True) for cell in row.find_parent("table").select("thead th")]
        if headers[:3] != ["展示", "一周", "まわり足"]:
            raise ValueError("unknown layout")
        cells = row.find_all("td", recursive=False)
        lap, turn = (float(c.get_text(strip=True)) for c in cells[1:3])
        if not (25 < lap < 55 and 7 < turn < 20):
            raise ValueError("missing measurement")
        times[lane] = (lap, turn)
    # Center on the six boats to limit the influence of water conditions.
    lap_mid, turn_mid = map(median, zip(*times.values()))
    return {lane: .5 * (_clip((lap_mid - lap) / .6) + _clip((turn_mid - turn) / .3))
            for lane, (lap, turn) in times.items()}


def _omura(soup, day, motors):
    tables = [table for table in soup.select("table") if "算出期間" in table.get_text()]
    if len(tables) != 1:
        raise ValueError("missing motor ledger")
    rows = [[c.get_text(strip=True) for c in r.find_all(["th", "td"], recursive=False)]
            for r in tables[0].select("tr")]
    header = rows[0]
    if header[:5] != ["No.", "算出期間", "節数", "勝率", "2連率"] or header[14] != "Ｆ":
        raise ValueError("unknown ledger layout")
    dates = [date(*map(int, re.match(r"^(\d{4})\.(\d+)\.(\d+)", cell).groups())) for cell in header[15:]]
    if dates != sorted(set(dates), reverse=True) or dates[0] >= day:
        raise ValueError("invalid ledger dates")
    by_motor = {}
    for row in rows[1:]:
        if not row or not row[0].isdigit() or int(row[0]) not in motors.values():
            continue
        motor = int(row[0])
        if motor in by_motor or len(row) != 15 + 2 * len(dates):
            raise ValueError("ambiguous motor")
        start, end = [date.fromisoformat(s.replace("/", "-")) for s in re.split("[〜～]", row[1])]
        if not (start <= end < day and day - end <= timedelta(days=60)):
            raise ValueError("stale or incomplete ledger")
        # Only completed meetings. Compare the last three uses with this motor's
        # own baseline, rather than adding the program's place rate a second time.
        finishes = []
        for meeting, sequence in zip(dates, row[15::2]):
            if not sequence or not start <= meeting <= end:
                continue
            ranks = re.findall("[1-6]", unicodedata.normalize("NFKC", sequence))
            if ranks:
                finishes.append(ranks)
            if len(finishes) == 3:
                break
        n = sum(map(len, finishes))
        if n < 8 or len(finishes) < 2:
            raise ValueError("insufficient history")
        baseline = float(row[4]) / 100
        if not 0 <= baseline <= 1:
            raise ValueError("invalid place rate")
        hits = sum(rank in "12" for meeting in finishes for rank in meeting)
        by_motor[motor] = _clip((hits - n * baseline) / ((n + 10) * .2))
    return {lane: by_motor[motor] for lane, motor in motors.items()}


def measure(venue, entries, day, expected, status):
    race = int(entries.race_no.iloc[0])
    if not 1 <= race <= 12 or not entries.race_no.eq(race).all():
        raise ValueError("invalid race")
    motors = dict(zip(entries.lane.astype(int), entries.motor_no.astype(int)))
    if len(set(motors.values())) != 6 or min(motors.values()) <= 0:
        raise ValueError("invalid motor assignments")
    label, template = MEASUREMENTS[venue]
    url = template.format(day=day, race=race)
    status["checked"] = {label: url}
    html = _download(url, int(time.time() // (60 if venue == "18" else 3600)))
    soup = BeautifulSoup(html, "html.parser")
    scores = _tokuyama(soup, day, race, expected, motors) if venue == "18" else _omura(soup, day, motors)
    status.update(sources={label: url}, strength_scores=scores, venue_source_status=f"{label}：6艇を照合")
    return scores
