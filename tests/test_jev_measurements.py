from datetime import date, datetime, time
from itertools import permutations

import pandas as pd
import pytest
import requests

from src import jev_correction as jev
from src import jev_venues as venues
from src import venue_strength, vertical_papers

DAY = date(2026, 12, 16)
IDS = {n: 4000 + n for n in range(1, 7)}


def tokuyama():
    names = "".join(f'<tr class="dcol{n}"><td class="toban">{rid}</td></tr>' for n, rid in IDS.items())
    times = "".join(
        f'<tr class="dcol{n}"><td>6.9</td><td>37.{n}</td><td>11.{n}</td>'
        f'<td>52</td><td class="cel7"><span class="top">{10+n}</span></td></tr>' for n in IDS)
    return ('<div class="btn_wrapper"><a class="on" href="?day=20261216&race=01"></a></div>'
            f'<table>{names}</table><table><thead><tr><th>展示</th><th>一周</th><th>まわり足</th>'
            f'</tr></thead><tbody>{times}</tbody></table>')


def omura():
    header = ["No.", "算出期間", "節数", "勝率", "2連率"] + [""] * 9 + ["Ｆ", "2026.12.3", "2026.11.27"]
    rows = [[10+n, "2026/05/24〜2026/12/07", 8, 5.5, 35] + [""] * 10 +
            ["121①" if n == 1 else "3445", "名前", "2114", "名前"] for n in IDS]
    return "<table>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
                              for row in [header] + rows) + "</table>"


@pytest.fixture
def predict(monkeypatch):
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 12, 16, 9))
    monkeypatch.setattr(jev, "judge_comments", lambda *a: pytest.fail("unexpected API request"))
    monkeypatch.setattr(jev, "supplement_official", lambda *a: pytest.fail("unexpected article request"))
    frame = pd.DataFrame({"trifecta": ["-".join(t) for t in permutations("123456", 3)], "probability": 1/120})
    entries = pd.DataFrame({"race_no": 1, "lane": list(IDS), "racer_id": list(IDS.values()), "motor_no": range(11, 17)})

    def run(venue, deadline=time(10), enabled=True):
        settings = jev.JevSettings(enabled=enabled, local_venues=venues.local_venue_codes("all"))
        result, status = jev.apply_jev_correction(frame, entries, venue, DAY, settings, deadline)
        assert (result is frame) != status["applied"]
        assert list(frame) == ["trifecta", "probability"]
        return result, status

    return run


@pytest.mark.parametrize("venue,html", [("18", tokuyama()), ("24", omura())])
def test_numeric_only_no_key(monkeypatch, predict, venue, html):
    urls = []
    monkeypatch.setattr(venue_strength, "_download", lambda url, bucket: urls.append(url) or html)
    result, status = predict(venue)
    assert len(urls) == 1 and "yosou" not in urls[0]
    assert status["numeric"] and status["applied"]
    assert result.adjusted_probability.sum() == pytest.approx(1)
    assert result.jev_correction_factor.between(.94, 1.06).all()
    assert result.adjusted_probability.iloc[0] > result.adjusted_probability.iloc[-1]
    assert not predict(venue, time(9))[1]["applied"]
    assert not predict(venue, enabled=False)[1]["applied"]
    assert len(urls) == 1


@pytest.mark.parametrize("venue,html", [
    ("18", tokuyama().replace("4005", "4007")),
    ("18", tokuyama().replace("37.6", "-")),
    ("18", tokuyama().replace("race=01", "race=11")),
    ("18", tokuyama().replace("20261216", "20261215")),
    ("18", tokuyama().replace(">16<", ">17<")),
    ("24", omura().replace("2026/12/07", "2026/12/16")),
    ("24", omura().replace("2026.12.3", "2026.12.17")),
    ("24", omura().replace(">16<", ">17<")),
    ("24", omura().replace("121①", "")),
])
def test_bad_measurement_skips_all(monkeypatch, predict, venue, html):
    monkeypatch.setattr(venue_strength, "_download", lambda *a: html)
    assert predict(venue)[1]["state"] == "skipped"


def test_failed_measurement(monkeypatch, predict):
    def fail(*args):
        raise requests.Timeout("private")
    monkeypatch.setattr(venue_strength, "_download", fail)
    status = predict("24")[1]
    assert status["state"] == "skipped" and "private" not in str(status)


def test_vertical_paper_dates():
    match = vertical_papers._matches_date
    assert match("2026年 12月16日", DAY, True)
    assert not match("2025年12月16日", DAY, True)
    assert match("12月16日（水）", DAY, False)
    assert not match("12月16日（日）", DAY, False)


def test_vertical_paper_does_not_mix_adjacent_races():
    chars = []
    for race, x in [(1, 850), (2, 422)]:
        def put(text, dx, dy, size=7.4):
            chars.append({"text": text, "x0": x + dx, "top": 86 + dy, "size": size})
        put(chr(64 + race), 0, 0, 39.7)
        for lane, number in IDS.items():
            for i, digit in enumerate(str(number)):
                put(digit, -53 - 35.6*(lane-1) + i*3.3, 25)
            right = 13.2 - 44.9*(lane-1)
            put(str(lane), right+11, 577, 4.5)
            for i, char in enumerate("足は良い" if race == 1 else "出足は弱い"):
                put(char, right, 578+i*7)
        for i, char in enumerate("山田が逃げる" if race == 1 else "田中が差す"):
            put(char, -248, 154+i*7)

    def read(race, ids=IDS, toda=True):
        return vertical_papers.parse_panel(chars, race, ids, {1: "山田 太郎", 2: "田中 次郎"}, toda, venues._prose)

    assert read(1).comments == dict.fromkeys(IDS, "足は良い")
    assert read(2).outlook == "2号艇が差す"
    assert not read(2, toda=False).comments
    assert not read(1, {**IDS, 6: 4007}).outlook
    assert not read(3).comments
