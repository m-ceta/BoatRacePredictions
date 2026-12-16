from datetime import date, datetime, time
from itertools import permutations

import pandas as pd
import pytest
import requests

from src import jev_correction as jev
from src import jev_venues as venues
from src import vertical_papers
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
    assert set(venues.local_venue_codes("all")) == {f"{number:02}" for number in range(1, 25)} - {"15", "21"}
    assert "21" in venues.local_venue_codes(["all", "21"])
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


def test_short_program_name_requires_verified_official_lineup(monkeypatch):
    full = {**NAMES, 1: "山田 太一郎"}
    names = {**NAMES, 1: "山田太一"}
    rows = "".join(f"[{lane}] {name} (A1/東京)" for lane, name in full.items())
    html = f"<title>2026/12/16</title>【1R】{rows}■前日予想 山田が逃げる。■進入"
    monkeypatch.setattr(venues, "_html", lambda *args: html)
    monkeypatch.setattr(venues, "official_lineup_names", lambda *args: {})
    context = RaceContext()
    venues.supplement_venue(context, DAY, "12", 1, IDS, names, True, False)
    assert not context.outlook
    monkeypatch.setattr(venues, "official_lineup_names", lambda *args: full)
    venues.supplement_venue(context, DAY, "12", 1, IDS, names, True, False)
    assert context.outlook == "1号艇が逃げる。"


def test_kiryu_only_paper_day_not_other_dates_in_meet():
    schedule = "11/27・28・29・30・12/1・2 最終日"
    assert venues._kiryu_date(schedule, date(2026, 12, 2))
    assert not venues._kiryu_date(schedule, date(2026, 12, 1))
    assert venues._kiryu_date("12/15・16・17 ２日目", DAY)
    assert not venues._kiryu_date("12/15・16・17", DAY)


def test_hamanako_numbered_comments_and_merged_outlook():
    rows = [[None, "選手コメント" if lane == 1 else "", str(lane), "出足良好", "1=2-3"] for lane in IDS]
    rows.append([None, "山田が逃げる。", None, None])
    result = venues._hamanako_article(rows, NAMES)
    assert result == RaceContext(dict.fromkeys(IDS, "出足良好"), "1号艇が逃げる。")
    rows[1][2] = "1"
    assert venues._hamanako_article(rows, NAMES) == RaceContext()


@pytest.mark.parametrize("venue", ["01", "05", "09", "13", "19", "22", "23"])
def test_pdf_drawing_order_and_abbreviated_names(venue):
    names = {**NAMES, 1: "山田 太一郎"}
    program = {**NAMES, 1: "山田太一"}
    rows = []
    for lane, number in IDS.items():
        if venue == "09":
            rows.append(f"◎ {lane}\n{number}/東京/32/A1\n{names[lane]} F1 .16 5.51")
        elif venue == "19":
            rows.append(f"○{lane}\n{number}（東京）\n{names[lane]} A1 F1\n" + "1\n" * 7 + "2 ○ ○ ○ 12---- 出足良好 9")
        else:
            rows.append(f"{lane} ◎ {number} {names[lane]} A1 6.00")
    if venue == "09":
        rows.extend(["123/456", "山田が", "先行", "して", "逃げ", "る。"])
    elif venue == "13":
        rows.insert(1, "123/456")
        rows.insert(4, "1＝3－4 , 1＝3－5")
        rows.append("10:30 山田が逃げる。")
    elif venue == "19":
        rows.extend(["123/456", "1=2-3", "1=2-4", "1=2-5", "1=2", "山田が逃げる。"])
    elif venue == "22":
        rows.extend(["10:30 123/456", "山田が逃げる。", "自信度60%"])
    elif venue == "23":
        rows.extend(["出足良好"] * 6 + ["123/456 65%", "1−5＝2、", "1−2＝3", "山田が逃げる。"])
    else:
        rows.extend(["123/456 3連単：1=2-3", "10:30", "山田が逃げる。"])
    text = "\n".join(rows)
    result = venues._paper_text(text, venue, IDS, program)
    assert result.outlook.startswith("1号艇が") and result.outlook.endswith("逃げる。")
    assert len(result.comments) == (6 if venue in {"19", "23"} else 0)
    assert venues._paper_text(text.replace("4001", "4888"), venue, IDS, program) == RaceContext()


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
    text = text.replace("伸びは上向いた", "Ｍの反応は良い")
    assert len(venues.parse_venue_tables(venues._mikuni_tables(text), IDS, NAMES).comments) == 6


def test_tokoname_two_lines_per_boat():
    header, *players = roster()
    table = [[None, *header]]
    for row in players:
        row[3] = "伸び○、出足△です。"
        table.extend([[None, *row], [None] * 5 + ["22.5"]])
    table.append([None, "山田が先行。", None, None, None, None])
    result = venues._tokoname_result([table], "", IDS, NAMES, 6)
    assert result.comments == dict.fromkeys(IDS, "伸び○、出足△です。")
    assert result.outlook == "1号艇が先行。"
    table[4][3] = "4899"
    assert not venues._tokoname_result([table], "", IDS, NAMES, 6).comments


@pytest.mark.parametrize("padding", [0, 1])
def test_miyajima_vertical_heading_and_results_excluded(padding):
    table = [["レース", "枠番", "期別\n登録番号", "選手名", "選手コメント"]]
    for lane, number in IDS.items():
        table.append(["", str(lane), f"90期\n{number}", NAMES[lane], "伸びは良い"])
        if lane == 4 and not padding:
            table.append(["締切", "", "", "", ""])
    table.extend([["進入", "展", "山田が先\n行する。", "3-2-1", "53,490"],
                  ["予想", "開"], ["コース", "予"], ["別ST", "想"]])
    table = [[None] * padding + row for row in table]
    result = venues.parse_venue_tables([table], IDS, NAMES, venue="17")
    assert result == RaceContext(dict.fromkeys(IDS, "伸びは良い"), "1号艇が先行する。")
    table.pop()
    assert not venues.parse_venue_tables([table], IDS, NAMES, venue="17").outlook


@pytest.mark.parametrize("venue", ["05", "06", "11", "13", "14"])
def test_paper_text_is_scoped_to_verified_six_and_excludes_tips(monkeypatch, venue):
    lines = []
    for lane, number in IDS.items():
        prefix = "" if venue == "06" else f"◎ {lane} "
        identity = "" if venue == "14" else f"{number} "
        lines.append(f"{prefix}{identity}{NAMES[lane]} A1 6.10 30 28.0 ○ ○ 12---------- 出足は良い 8")
    if venue == "06":
        lines.extend(["行き足は良い"] * 6 + ["進入予想 自信度", "123/456 70%", "フォーカス", "1=2-3", "1-3-2"])
    elif venue == "13":
        lines.extend(["123/456", "1＝2－3", "1＝3－2", "1－2－4"])
    elif venue == "14":
        lines.append("123/456 1=2-3 60%")
    else:
        lines.append("123/456 3連単：1＝2－3")
    lines.extend(["山田が先行。", "次の予想", "田中がまくる。"])
    text = "\n".join(lines)
    monkeypatch.setattr(venues, "_pdf_data", lambda *args: ([], text))
    result = venues._venue_pdf("test", DAY, venue, IDS, NAMES)
    assert result.outlook == "1号艇が先行。"
    assert len(result.comments) == (6 if venue in {"06", "14"} else 0)
    assert venues._paper_text(text.replace("田中", "吉田"), venue, IDS, NAMES) == RaceContext()
    assert venues._paper_text(text + "\n" + text, venue, IDS, NAMES) == RaceContext()
    if venue != "14":
        assert venues._paper_text(text.replace("4003", "4999"), venue, IDS, NAMES) == RaceContext()
    text = text.replace("山田が先行。", "\f山田が先行。")
    assert not venues._venue_pdf("test", DAY, venue, IDS, NAMES).outlook


def test_ashiya_ignores_history_and_focus():
    table = "<table><tr><th>枠</th><th>級別</th><th>登番選手名</th><th>モーター</th><th>選手コメント</th></tr>"
    for lane, number in IDS.items():
        table += f"<tr><td>{lane}</td><td>A2</td><td>{number} 名前</td><td>10</td><td>出足が良い</td></tr><tr><td>20.2</td></tr>"
    tab = """<script>$(".yosou_race_tab_list").html("<a class='tab_race selected' data-day='20261216'
             data-race='1' data-req='syussou'>1R</a>")</script>"""
    html = f"{tab}2026年12月15日 {table}</table> 記者予想（前日）フォーカス 1-2-3 コメント ①が逃げる。 JLCデータ予想"
    assert venues.parse_venue_html(html, "21", DAY, 1, IDS, NAMES) == RaceContext(dict.fromkeys(IDS, "出足が良い"), "1号艇が逃げる。")
    for bad in (html.replace("20261216", "20261215"), html.replace("4001", "4050"), html.replace("race='1'", "race='11'")):
        result = venues.parse_venue_html(bad, "21", DAY, 1, IDS, NAMES)
        assert not result.comments and not result.outlook


def test_ashiya_between_meetings():
    result = venues.parse_venue_html("次節開催までしばらくお待ちください", "21", DAY, 1, IDS, NAMES)
    assert result.notices and not result.comments and not result.outlook


def test_ashiya_loads_dynamic_table(monkeypatch):
    monkeypatch.setattr(venues, "_html", lambda *a: '<div id="js-ajaxYosouTable"></div>')
    calls = []

    def get(url, limit, referer, *, ajax):
        calls.append((url, referer, ajax))
        return b""

    monkeypatch.setattr(venues, "download_public", get)
    venues._ashiya_table.cache_clear()
    context = RaceContext()
    venues.supplement_venue(context, DAY, "21", 2, IDS, NAMES, True, True)
    assert calls == [("https://www.boatrace-ashiya.com/sp/ajax/ajax_yosou.php?targetday=20261216&race=2&req=syussou&run=0",
                      context.checked["場別予想ページ"], True)]
    assert not context.sources
    venues._ashiya_table.cache_clear()


@pytest.mark.parametrize("venue", sorted(venues.LOCAL_VENUES - venues.MEASUREMENTS.keys()))
def test_bounded_requests_and_nonfatal_failure(monkeypatch, venue):
    urls = []

    def fail(url, bucket):
        urls.append(url)
        raise requests.Timeout("private")

    monkeypatch.setattr(venues, "_html", fail)
    monkeypatch.setattr(venues, "_pdf_data", fail)
    monkeypatch.setattr(vertical_papers, "_paper", fail)
    context = RaceContext()
    venues.supplement_venue(context, DAY, venue, 12, IDS, NAMES, True, True)
    limit = 3 if venue == "06" else 2  # HTML, PDF index, PDF
    assert 1 <= len(urls) <= limit and urls == list(context.checked.values())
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


def test_tokoname_coordinates_without_table_lines_between_columns(monkeypatch):
    from types import SimpleNamespace

    sixth = [5065, 4422, 5110, 3827, 5089, 5378]
    eighth = [4220, 4866, 5085, 3888, 5455, 3908]
    numbers = sixth + eighth
    class Page:
        width, height = 600, 800
        edges = [
            {"orientation": "v", "x0": pos, "top": 0, "bottom": 280} for pos in (360, 540)
        ] + [
            {"orientation": "h", "top": pos, "x0": 25, "x1": 575} for pos in range(20, 261, 20)
        ]

        def search(self, pattern, **kwargs):
            if "コ" in pattern:
                return [{"x0": 430, "x1": 470, "top": 5, "bottom": 15}]
            return [{"text": str(number), "top": 22 + index * 20, "bottom": 28 + index * 20, "x1": 120}
                    for index, number in enumerate(numbers)]

        def crop(self, bounds):
            left, top, right, bottom = bounds
            assert (left, right, bottom - top) == (360, 540, 20)
            return SimpleNamespace(extract_text=lambda **kwargs: "出足は良い" if top < 140 else "伸びが良い")

    tables = venues._tokoname_rows(Page())
    monkeypatch.setattr(venues, "_pdf_data", lambda *args: (tables, ""))
    for race, lineup, comment in [(6, sixth, "出足は良い"), (8, eighth, "伸びが良い")]:
        expected = dict(enumerate(lineup, 1))
        result = venues._venue_pdf("test", DAY, "08", expected, {}, race)
        assert result.comments == dict.fromkeys(IDS, comment)
        expected[4] = 4000
        result = venues._venue_pdf("test", DAY, "08", expected, {}, race)
        assert not result.comments and f"常滑{race}R" in result.notices[0] and "5/6" in result.notices[0]


def test_jev_wrong_race_result_is_not_shown(monkeypatch):
    from types import SimpleNamespace
    from app import jev_ui

    errors = []
    state = {"jev_last_result": {"race": "6R"}}
    monkeypatch.setattr(jev_ui.st, "error", errors.append)
    monkeypatch.setattr(jev_ui.st, "session_state", state)
    prediction = SimpleNamespace(venue_code="08", race_date=DAY, race_no=6)
    assert jev_ui.prediction_matches_selection(prediction, DAY, "08", 6)
    assert not jev_ui.prediction_matches_selection(prediction, DAY, "08", 8)
    assert "jev_last_result" not in state and "8R" in errors[0]
