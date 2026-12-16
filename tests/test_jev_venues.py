from datetime import date, datetime, time
from itertools import permutations

import pandas as pd
import pytest
import requests

from src import jev_correction as jev
from src import jev_venues as venues
from src.jev_official import RaceContext

DAY = date(2026, 12, 16)
IDS = {lane: 4000 + lane for lane in range(1, 7)}
NAMES = dict(enumerate(["山田 太郎", "田中 次郎", "林 三郎", "鈴木 四郎", "佐藤 五郎", "高橋 六郎"], 1))


def roster():
    return [["印", "枠", "登番（支部）\n選手名", "選手\nコメント", "早見"]] + [
        ["◎", str(lane), f"{number} (東京)\n{NAMES[lane]}", "伸びは良い" if lane == 1 else "未掲載", "12"]
        for lane, number in IDS.items()
    ]


def karatsu():
    rows = "<br>".join(f"{lane} ◎ {number} {NAMES[lane]} (佐賀支部･佐賀出身 A1)" for lane, number in IDS.items())
    return ("2026年12月16日 11R 一般<br>" + rows +
            "◆【前日】予想 [予想ｺﾒﾝﾄ] 山田が逃げ、田中が差す。 自信度70% [進入予想] 123/456"
            "◆選手ｺﾒﾝﾄ･ﾓｰﾀｰ評価<br>･田中 次郎 ｺﾒﾝﾄ:出足は良い。 ﾓｰﾀｰ(出足):◎"
            "過去ｺﾒﾝﾄ ･山田 太郎 ｺﾒﾝﾄ:伸びは普通。 ﾓｰﾀｰ(出足):○")


def test_local_selection(monkeypatch):
    assert venues.local_venue_codes("") == ()
    assert venues.local_venue_codes(["8", 23, "08", "25", "15"]) == ("08", "23")
    assert set(venues.local_venue_codes("all")) == {f"{number:02}" for number in range(1, 25)} - {"15", "18", "24"}
    monkeypatch.setenv("JEV_LOCAL_VENUES", "8, 24, 18")
    assert jev.JevSettings.from_environment().local_venues == ("08", "18", "24")


def test_karatsu():
    html = karatsu()
    result = venues.parse_venue_html(html, "23", DAY, 11, IDS, {})
    assert result.comments == {1: "伸びは普通。", 2: "出足は良い。"}
    assert result.outlook == "1号艇が逃げ、2号艇が差す。"
    for before, after in [("4003", "4002"), ("16日", "15日"), ("11R", "1R")]:
        assert venues.parse_venue_html(html.replace(before, after), "23", DAY, 11, IDS, {}) == RaceContext()


def test_suminoe_matches_all_names_and_date():
    rows = "<br>".join(f"[{lane}] ◎ {name} (B1/佐賀）" for lane, name in NAMES.items())
    html = ("<title>2026/12/16 住之江</title>■レース展望 山田は混戦。"
            f"【1R】{rows}■前日予想 山田が先行し、③コースから田中が追走。■進入 123456 ■フォーカス 1-2-3"
            "【2R】■前日予想 別の予想。■進入")
    names = {lane: name.replace(" ", "") for lane, name in NAMES.items()}
    assert venues.parse_venue_html(html, "12", DAY, 1, IDS, names).outlook == "1号艇が先行し、3コースから2号艇が追走。"
    for before, after in [("12/16", "12/17"), ("高橋", "高木"), ("【1R】", "【11R】")]:
        assert not venues.parse_venue_html(html.replace(before, after), "12", DAY, 1, IDS, names).outlook


def test_tables_exact_match_and_ambiguity():
    table = roster()
    table.extend([["進入予想", "1-2-3"], ["展望", "①が先行する。"]])
    wrong = roster()
    wrong[2][2] = "4910"
    assert venues.parse_venue_tables([wrong, table], IDS, NAMES) == RaceContext({1: "伸びは良い"}, "1号艇が先行する。")
    assert venues.parse_venue_tables([table, table], IDS, NAMES) == RaceContext()
    assert venues.parse_venue_tables([wrong], IDS, NAMES) == RaceContext()
    table[2][1] = "3"
    assert venues.parse_venue_tables([table], IDS, NAMES) == RaceContext()


def test_name_only_and_outlook_only_tables():
    table = [["枠番", "選手名", "選手コメント"]] + [[str(lane), name, "出足が良い"] for lane, name in NAMES.items()]
    assert len(venues.parse_venue_tables([table], IDS, NAMES).comments) == 6
    assert not venues.parse_venue_tables([table], IDS, {}).comments
    table = [["艇", "印", "登番", "選手名"]] + [[str(lane), "◎", str(number), NAMES[lane]] for lane, number in IDS.items()]
    table.extend([["前日予想", "1-3-2"], ["コメント", "田中が攻める。"]])
    assert venues.parse_venue_tables([table], IDS, NAMES).outlook == "2号艇が攻める。"


def test_mikuni_lines():
    text = "\n".join(f"◎ {lane} {number} {NAMES[lane]} A2 30.6 33.8 ２２ ６１ －４ ２２ ２５ －－ 伸びは上向いた 11"
                     for lane, number in IDS.items())
    assert venues.parse_venue_tables(venues._mikuni_tables(text), IDS, NAMES).comments == dict.fromkeys(IDS, "伸びは上向いた")


def test_ashiya_ignores_history_and_focus():
    table = "<table><tr><th>枠</th><th>級別</th><th>登番選手名</th><th>モーター</th><th>選手コメント</th></tr>"
    for lane, number in IDS.items():
        table += f"<tr><td>{lane}</td><td>A2</td><td>{number} 名前</td><td>10</td><td>出足が良い</td></tr><tr><td>20.2</td></tr>"
    html = f"2026年12月16日 {table}</table> 記者予想（前日）フォーカス 1-2-3 コメント ①が逃げる。 JLCデータ予想"
    assert venues.parse_venue_html(html, "21", DAY, 1, IDS, NAMES) == RaceContext(dict.fromkeys(IDS, "出足が良い"), "1号艇が逃げる。")


def test_omura_skips_history_and_requires_registered_racers():
    html = "<table><tr><th>選手名</th><th>コメント</th><th>過去コメント</th></tr>" + "".join(
        f'<tr><td><a href="/?toban={number}">{NAMES[lane]}</a></td><td>足は良い</td><td>過去のコメント</td></tr>'
        for lane, number in IDS.items()) + "</table>"
    assert venues._omura_comments(html, IDS) == (dict.fromkeys(IDS, "足は良い"), NAMES)
    assert venues._omura_comments(html.replace("4004", "4010"), IDS) == ({}, {})
    rows = "".join(f"<tr><td>◎</td><td>{lane}号艇</td><td>{number}選手</td></tr>" for lane, number in IDS.items())
    article = f'<table>{rows}</table><img alt="予想コメント">田中が先行。<img alt="進入予想">1-2-3'
    assert venues.parse_venue_html(article, "24", DAY, 1, IDS, NAMES).outlook == "2号艇が先行。"


@pytest.mark.parametrize("venue", sorted(venues.LOCAL_VENUES))
def test_bounded_requests_and_nonfatal_failure(monkeypatch, venue):
    urls = []

    def fail(url, bucket):
        urls.append(url)
        raise requests.Timeout("private")

    monkeypatch.setattr(venues, "_html", fail)
    monkeypatch.setattr(venues, "_pdf_data", fail)
    context = RaceContext()
    venues.supplement_venue(context, DAY, venue, 12, IDS, NAMES, True, True)
    assert 1 <= len(urls) <= 2 and urls == list(context.checked.values())
    assert not context.sources and "private" not in str(context.notices)
    assert all(url.startswith("https://") and "{" not in url for url in urls)
    if venue == "03":
        assert urls[0].endswith("/11-12.pdf")


@pytest.mark.parametrize("failure", [True, False])
def test_correction_and_fallback(monkeypatch, failure):
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 12, 16, 10))
    monkeypatch.setattr(venues, "_html", lambda *args: karatsu().replace("4001", "4101") if failure else karatsu())
    monkeypatch.setattr(venues, "_pdf_data", lambda *args: ([], ""))
    calls = []

    def national(context, *args):
        if not context.comments:
            context.comments = {1: "全国の補足"}

    def judge(comments, settings, source_hash, expected, outlook=""):
        calls.append((comments, outlook))
        return {"boat1_turn": 1.0}, False, "mock"

    monkeypatch.setattr(jev, "supplement_official", national)
    monkeypatch.setattr(jev, "judge_comments", judge)
    entries = pd.DataFrame({"lane": list(IDS), "racer_id": list(IDS.values()), "race_no": 11})
    settings = jev.JevSettings(enabled=True, api_key="mock", local_venues=("23",), use_forecast=True)
    frame = pd.DataFrame({"trifecta": ["-".join(map(str, ticket)) for ticket in permutations(IDS, 3)],
                          "adjusted_probability": 1 / 120})
    corrected, status = jev.apply_jev_correction(frame, entries, "23", DAY, settings, time(11))
    assert corrected.adjusted_probability.sum() == pytest.approx(1)
    assert len(calls) == 1 and status["applied"]
    assert "追走" not in str(status) and "逃げ" not in str(status)
    if failure:
        assert calls == [({1: "全国の補足"}, "")]
    else:
        assert calls[0][0][2] == "出足は良い。" and "1号艇が逃げ" in calls[0][1]
        assert list(status["checked"]) == ["場別予想ページ"]


def test_repeated_pdf_header_and_outlook():
    class Page:
        def extract_tables(self):
            wrong = roster()
            wrong[2][2] = "4900"
            return [wrong, roster()[1:] + [["フォーカス\n展望", "自信度40%"], ["①が先マイ。"]]]

    tables = venues._page_tables(Page())
    assert venues.parse_venue_tables(tables, IDS, NAMES) == RaceContext({1: "伸びは良い"}, "1号艇が先マイ。")


def test_separate_comment_section_requires_matching_surnames():
    first = [row[:3] for row in roster()]
    second = [["枠", "選手名", "コメント"]] + [
        [str(lane), name.split()[0], "直線は強い"] for lane, name in NAMES.items()
    ]
    assert venues.parse_venue_tables([first, second], IDS, NAMES, separate_comments=True).comments == dict.fromkeys(IDS, "直線は強い")
    second[1][1] = "田中"
    assert not venues.parse_venue_tables([first, second], IDS, NAMES, separate_comments=True).comments


def test_fukuoka_excludes_previous_comments():
    rows = "".join(
        f"<tr><td>{lane}</td><td>A1/東京<br>{NAMES[lane]}<br>{number}/東京/30</td>"
        "<td>足は普通</td><td>過去コメント：伸び抜群</td></tr>" for lane, number in IDS.items())
    html = ("12月16日 <table><tr><th>艇番</th><th>登録番号/出身地/年齢</th>"
            f"<th>選手コメント</th><th>過去コメント</th></tr>{rows}</table>"
            "<table><tr><th>予想コメント</th><th>自信度</th></tr><tr><td>山田が逃げる。</td><td>70%</td></tr></table>")
    names = {lane: name.replace(" ", "") for lane, name in NAMES.items()}
    result = venues.parse_venue_html(html, "22", DAY, 1, IDS, names)
    assert result == RaceContext(dict.fromkeys(IDS, "足は普通"), "1号艇が逃げる。")


def test_static_pdf_needs_date(monkeypatch):
    monkeypatch.setattr(venues, "_pdf_data", lambda *args: ([roster()], "12月15日"))
    assert not venues._venue_pdf("test", DAY, "03", IDS, NAMES).comments


def test_secrets_and_cache_revision(monkeypatch):
    from app import jev_ui
    monkeypatch.setattr(jev_ui.st, "secrets", {"jev_local_venues": ["08", "23"]})
    settings = jev_ui.read_jev_settings()
    assert settings.local_venues == ("08", "23")
    assert jev_ui.settings_revision(settings) != jev_ui.settings_revision(jev.JevSettings())


def tokoname_text():
    rows = [f"{number} (福岡)\n{NAMES[lane]} A1 .17 6.15\n１/５ ４/２ 伸びは良い。\n9"
            for lane, number in IDS.items()]
    return "選手コメント\n12:12\n" + "\n".join(rows) + "\n123/456\n前日予想\n3連単\n1-2-3\n山田が逃げる。 記者印 枠"


def test_tokoname_text_requires_exact_order():
    article = tokoname_text()
    result = venues._tokoname_text(article, IDS, NAMES)
    assert result.comments == dict.fromkeys(IDS, "伸びは良い。")
    assert result.outlook == "1号艇が逃げる。"
    for invalid in [article.replace("4003", "4010"), article.replace("4003", "2 4003"),
                    article.replace("山田", "上田"), article + "\n" + article]:
        assert venues._tokoname_text(invalid, IDS, NAMES) == RaceContext()


@pytest.mark.parametrize("enabled", [True, False])
def test_tokoname_settings_through_jev(monkeypatch, enabled):
    from app import jev_ui
    secrets = {"jev_enabled": True, "jev_api_key": "dummy"}
    if enabled:
        secrets["jev_local_venues"] = "all"
    monkeypatch.setattr(jev_ui.st, "secrets", secrets)
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 12, 16, 11))
    monkeypatch.setattr(jev, "supplement_official", lambda *args: None)
    calls = []
    pdf = "https://www.boatrace-tokoname.jp/uploads/cdn/pdf/z_yosou/20261216.pdf?p=20261216080202"

    def index(url, bucket):
        calls.append("index")
        return f'<a href="https://example.org/{pdf}">PDF</a><a href="{pdf}">前日予想</a>'

    def download(url, bucket):
        calls.append(url)
        return [], tokoname_text()

    def judge(comments, *args, **kwargs):
        calls.append(len(comments))
        return {"boat1_turn": 1.0}, False, "mock"

    monkeypatch.setattr(venues, "_html", index)
    monkeypatch.setattr(venues, "_pdf_data", download)
    monkeypatch.setattr(jev, "judge_comments", judge)
    entries = pd.DataFrame({"lane": list(IDS), "racer_id": list(IDS.values()), "race_no": 5,
                            "racer_name": list(NAMES.values())})
    frame = pd.DataFrame({"trifecta": ["-".join(map(str, ticket)) for ticket in permutations(IDS, 3)],
                          "adjusted_probability": 1 / 120})
    _, status = jev.apply_jev_correction(frame, entries, "08", DAY, jev_ui.read_jev_settings(), time(12, 12))
    if enabled:
        assert calls == ["index", pdf, 6] and status["applied"]
        assert "6/6" in status["venue_source_status"]
    else:
        assert not calls and not status["applied"]
        assert "jev_local_venues" in status["venue_source_status"]
