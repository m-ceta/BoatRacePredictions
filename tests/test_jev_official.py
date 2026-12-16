from datetime import date, datetime, time
from itertools import permutations

import pandas as pd
import pytest
import requests

from src import jev_correction as jev
from src import jev_official as official


DAY = date(2026, 11, 10)
IDS = dict(enumerate(range(4001, 4007), 1))
NAMES = ["山田　　太郎", "田中　　次郎", "中村　　三郎", "渡辺　　四郎", "佐藤　　五郎", "鈴木　　六郎"]


def link(venue, race=12, title="12R"):
    return f'<a href="/owpc/pc/race/racelist?rno={race}&amp;jcd={venue}&amp;hd=20261110">{title}</a>'


def pit(venue):
    rows = "".join(
        f"<tr><td>{lane}</td><td></td><td>{registration} / A1</td>"
        f"<td>{'伸びは良い（コメント自信度・・★★☆）' if lane == 1 else '－'}</td><td>前走</td></tr>"
        for lane, registration in IDS.items()
    )
    return link(venue, title="出走表") + f"<table><tr><th>ピットレポート</th></tr>{rows}</table>"


def index(venue, race=12, text="山田が逃げ、田中が差して追走。"):
    profiles = "".join(
        f'<td><a href="/owpc/pc/data/racersearch/profile?hd=20261110&toban={registration}">{NAMES[lane-1]}</a></td>'
        for lane, registration in IDS.items()
    )
    return (
        f"<table><tr><td>{link(venue)}</td>{profiles}</tr></table>"
        f"<h3>５日目　推奨レース展望</h3><div>{link(venue, race)}</div><p><img>{text}</p>"
        f"<h3>５日目　熱戦レース</h3>{link(venue)}<p>鈴木が逆転し１着でゴール。</p>"
    )


def test_only_target_race_and_identified_boats():
    args = (DAY, "14", 12, IDS)
    assert official.parse_pitreport(pit("14"), *args) == {1: "伸びは良い"}
    assert official.parse_recommended_outlook(index("14"), *args) == "1号艇が逃げ、2号艇が差して追走。"
    assert not official.parse_recommended_outlook(index("14", race=1), *args)
    assert not official.parse_recommended_outlook(index("14", text=""), *args)
    assert not official.parse_recommended_outlook(index("14").replace("鈴木", "山田").replace("田中が", "山田が"), *args)
    for html, parser in [(pit("14"), official.parse_pitreport), (index("14"), official.parse_recommended_outlook)]:
        for before, after in [("4006", "4001"), ("20261110", "20261111"), ("jcd=14", "jcd=15"), ("rno=12", "rno=1")]:
            assert not parser(html.replace(before, after), *args)


def predict(venue, deadline=time(16), courses=range(1, 7)):
    entries = pd.DataFrame({"lane": list(IDS), "racer_id": list(IDS.values()), "race_no": 12, "course": courses})
    frame = pd.DataFrame({"trifecta": ["-".join(map(str, ticket)) for ticket in permutations(IDS, 3)],
                          "adjusted_probability": 1 / 120})
    return jev.apply_jev_correction(frame, entries, venue, DAY,
                                    jev.JevSettings(enabled=True, api_key="test", use_forecast=True), deadline)


@pytest.fixture
def calls(monkeypatch):
    requests_sent = []
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 11, 10, 15))
    monkeypatch.setattr(jev, "_download_pdf", lambda *args: pytest.fail("Unexpected PDF request"))

    def judge(comments, settings, digest, expected, outlook=""):
        requests_sent.append((comments, outlook))
        ratings = {"boat1_turn": 1.} if comments else {}
        if outlook:
            ratings.update(outlook_primary="boat1", outlook_primary_evidence="sentence1")
        return ratings, False, "mock"

    monkeypatch.setattr(jev, "judge_comments", judge)
    return requests_sent


@pytest.mark.parametrize("number", range(1, 25))
def test_all_venues(monkeypatch, calls, number):
    venue = f"{number:02}"

    def get(url, minute):
        assert f"hd=20261110&jcd={venue}" in url
        if "pitreport" in url:
            assert url.endswith("&rno=12")
            return pit(venue)
        assert "raceindex" in url
        return index(venue)

    if number == 15:
        monkeypatch.setattr(jev, "_download_pdf", lambda *args: (b"invalid", "test"))
    monkeypatch.setattr(official, "_official_html", get)
    frame, status = predict(venue)
    assert calls == [({1: "伸びは良い"}, "1号艇が逃げ、2号艇が差して追走。")]
    assert status["applied"] and status["forecast_applied"] and status["comment_count"] == 1
    assert "追走" not in str(status)
    assert frame.adjusted_probability.sum() == pytest.approx(1)
    assert frame.jev_correction_factor.between(.9, 1.1).all()


@pytest.mark.parametrize("available", ["pitreport", "raceindex", "none"])
def test_independent_sources(monkeypatch, calls, available):
    def get(url, minute):
        if available not in url:
            raise requests.Timeout("private")
        return pit("14") if available == "pitreport" else index("14")

    monkeypatch.setattr(official, "_official_html", get)
    frame, status = predict("14")
    assert "private" not in str(status)
    if available == "none":
        assert not calls and not status["applied"]
        assert "jev_correction_factor" not in frame
    else:
        assert len(calls) == 1 and status["applied"]
        assert status["forecast_applied"] == (available == "raceindex")
        questions = jev.build_questions(*calls[0])
        assert len(questions) == (6 if available == "raceindex" else 3)


def test_no_request_without_open_deadline_or_for_changed_entry_outlook(monkeypatch, calls):
    monkeypatch.setattr(official, "_official_html", lambda *args: pytest.fail("Unexpected request"))
    for deadline in (time(15), None):
        assert not predict("14", deadline)[1]["applied"]
    assert not calls
    monkeypatch.setattr(official, "_official_html", lambda url, minute: pit("14") if "pitreport" in url else pytest.fail())
    assert predict("14", courses=[2, 1, 3, 4, 5, 6])[1]["applied"]
    assert calls == [({1: "伸びは良い"}, "")]


def test_deadline_crossed_during_fetch(monkeypatch, calls):
    clock = iter([datetime(2026, 11, 10, 15, 59), datetime(2026, 11, 10, 16)])
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: next(clock))
    monkeypatch.setattr(official, "_official_html", lambda url, minute: pit("14") if "pitreport" in url else index("14"))
    frame, status = predict("14")
    assert not calls and "締切" in status["message"]
    assert "jev_correction_factor" not in frame
