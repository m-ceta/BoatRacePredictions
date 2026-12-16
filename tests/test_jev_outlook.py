from dataclasses import replace
from datetime import date, datetime, time
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import jev_correction as jev
from src.jev_outlook import build_outlook_questions, grounded_outlook_rules, outlook_ticket_scores


@pytest.fixture(autouse=True)
def before_start(monkeypatch):
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 12, 8, 9))
    monkeypatch.setattr("src.jev_official._official_html", lambda *args: "")


OUTLOOK = "5号艇が仕掛けて突破する。6号艇はマーク差しで追走する。1号艇は内で粘る。"


def source_table(ids):
    return [["印", "枠", "登番", "選手名", "選手コメント", "早見"]] + [
        ["", str(lane), str(registration), "name", "足は普通", ""]
        for lane, registration in enumerate(ids, 1)
    ] + [
        ["フォーカス\n展望", None, None, "", None, "自信度40%"],
        [None, None, None, "⑤が仕掛けて突破する。⑥はマーク差しで追走する。①は内で粘る。", None, None],
    ]


def source_frame():
    import itertools
    return pd.DataFrame({
        "trifecta": ["-".join(map(str, p)) for p in itertools.permutations(range(1, 7), 3)],
        "probability": np.full(120, 1 / 120),
        "adjusted_probability": np.full(120, 1 / 120),
    })


def judged_relations():
    ratings = {f"boat{i}_{dim}": 0. for i in range(1, 7) for dim in jev.DIMENSIONS}
    ratings.update({
        "outlook_primary": "boat5", "outlook_primary_evidence": "sentence1",
        "outlook_beneficiary": "boat6", "outlook_beneficiary_evidence": "sentence2",
        "outlook_remain": "boat1", "outlook_remain_evidence": "sentence3",
    })
    return ratings


def test_outlook_is_kept_separate_and_belongs_to_the_matching_six_boats():
    first = source_table(range(4001, 4007))
    second = source_table(range(4101, 4107))
    second[-1][3] = "②が差して先頭に立つ。"
    expected = dict(enumerate(range(4001, 4007), 1))
    context = jev.comments_from_tables([first, second], expected, include_forecast=True)
    assert context["outlook"] == OUTLOOK
    assert context["comments"] == {lane: "足は普通" for lane in range(1, 7)}
    assert "40%" not in json.dumps(context)
    assert jev.comments_from_tables([first], expected) == context["comments"]


def test_comments_alone_never_create_an_outlook():
    table = source_table(range(4001, 4007))[:-2]
    context = jev.comments_from_tables([table], dict(enumerate(range(4001, 4007), 1)), include_forecast=True)
    assert context["outlook"] == ""


def test_roles_need_confident_answers_and_evidence_about_the_same_boat():
    rules = grounded_outlook_rules(judged_relations(), OUTLOOK)
    assert (rules["primary"], rules["beneficiary"], rules["remain"]) == (5, 6, 1)
    assert rules["evidence"]["primary"] == "5号艇が仕掛けて突破する"
    choices = judged_relations()
    choices["outlook_primary_evidence"] = "sentence2"
    assert grounded_outlook_rules(choices, OUTLOOK)["primary"] is None
    assert grounded_outlook_rules({}, OUTLOOK)["primary"] is None


def test_unconfirmed_entry_change_is_not_used_as_a_fact():
    text = "5号艇がセンターに引くなら一発に注意。6号艇はマーク差しで追走する。"
    rules = grounded_outlook_rules(judged_relations(), text)
    assert rules["primary"] is None
    assert rules["conditional_skipped"] == ["primary"]
    np.testing.assert_array_equal(outlook_ticket_scores([(5, 6, 1), (1, 2, 3)], rules), [0., 0.])


def test_relationships_reward_following_the_attacker_not_an_unrelated_head():
    rules = grounded_outlook_rules(judged_relations(), OUTLOOK)
    scores = outlook_ticket_scores([(5, 6, 1), (5, 2, 3), (6, 5, 1), (1, 2, 3)], rules)
    assert scores[0] > scores[1] > scores[2] > scores[3]
    assert scores[0] == pytest.approx(1.)


def test_combined_correction_stays_bounded_normalized_and_does_not_mutate_v1():
    original = source_frame()
    ratings = judged_relations()
    rules = grounded_outlook_rules(ratings, OUTLOOK)
    corrected = jev.correct_probabilities(original, ratings, .1, rules, .08)
    assert corrected.adjusted_probability.sum() == pytest.approx(1.)
    assert corrected.jev_correction_factor.between(.9, 1.1).all()
    assert "jev_correction_factor" not in original
    by_ticket = corrected.set_index("trifecta")
    assert by_ticket.loc["5-6-1", "adjusted_probability"] > by_ticket.loc["1-2-3", "adjusted_probability"]
    zeroed = jev.correct_probabilities(original, ratings, 0., rules, 0.)
    np.testing.assert_allclose(zeroed.adjusted_probability, original.adjusted_probability)


def test_choice_schema_and_certainty_filter_cover_outlook_answers():
    questions = build_outlook_questions(OUTLOOK)
    assert len(questions) == 6
    payload = {"answers": {}}
    desired = judged_relations()
    for name, question in questions.items():
        choice = desired[name]
        payload["answers"][name] = {
            "choice": choice, "confidence": .95,
            "probabilities": {key: float(key == choice) for key in question["criteria"]},
        }
    assert jev.validate_answers(payload, questions) == {k: desired[k] for k in questions}
    payload["answers"]["outlook_primary"]["confidence"] = .1
    assert jev.validate_answers(payload, questions)["outlook_primary"] == "unknown"


def test_outlook_gets_its_own_cache_entry_but_uses_a_single_request(monkeypatch, tmp_path):
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        answers = {}
        for name, question in kwargs["json"]["questions"].items():
            answers[name] = {"choice": "unknown", "confidence": .95,
                             "probabilities": {k: float(k == "unknown") for k in question["criteria"]}}
        return SimpleNamespace(status_code=200, json=lambda: {"model": "test", "answers": answers})

    monkeypatch.setattr(jev.requests, "post", post)
    monkeypatch.setattr(jev.time, "monotonic", lambda: 100.)
    monkeypatch.setattr(jev, "_LAST_CALL", 0.)
    settings = jev.JevSettings(enabled=True, api_key="secret", cache_dir=tmp_path, use_forecast=True)
    comments = {i: "足は普通" for i in range(1, 7)}
    jev.judge_comments(comments, settings, "pdf", {})
    monkeypatch.setattr(jev, "_LAST_CALL", 0.)
    _, cached, _ = jev.judge_comments(comments, settings, "pdf", {}, outlook=OUTLOOK)
    assert not cached and len(posts) == 2
    assert len(posts[0]["questions"]) == 18
    assert len(posts[1]["questions"]) == 24
    assert posts[1]["state"]["outlook"] == OUTLOOK
    _, cached, _ = jev.judge_comments(comments, settings, "pdf", {}, outlook=OUTLOOK)
    assert cached and len(posts) == 2


def test_application_uses_selected_outlook_and_fails_safely(monkeypatch):
    monkeypatch.setattr(jev, "_download_pdf", lambda *a: (b"%PDF-source", "https://example.test/pdf"))
    monkeypatch.setattr(jev, "extract_pdf_race_context", lambda *a: {
        "comments": {i: "足は普通" for i in range(1, 7)}, "outlook": OUTLOOK,
    })
    calls = []

    def judge(*args, **kwargs):
        calls.append(kwargs["outlook"])
        return judged_relations(), False, "test"

    monkeypatch.setattr(jev, "judge_comments", judge)
    source = source_frame()
    lineup = pd.DataFrame({"lane": range(1, 7), "racer_id": range(4001, 4007)})
    settings = jev.JevSettings(enabled=True, api_key="secret", use_forecast=True)
    result, status = jev.apply_jev_correction(source, lineup.assign(race_no=1), "15", date(2026, 12, 8), settings, time(10))
    assert calls == [OUTLOOK]
    assert status["forecast_applied"] and status["applied"]
    assert result.adjusted_probability.sum() == pytest.approx(1.)
    original, status = jev.apply_jev_correction(source, lineup, "15", date(2026, 12, 8), replace(settings, enabled=False))
    assert original is source and not status["applied"]
    assert calls == [OUTLOOK]


def test_streamlit_no_is_default_and_each_venue_opts_in_separately(monkeypatch, tmp_path):
    import tempfile
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = AppTest.from_string('''
import streamlit as st
from app.jev_ui import render_jev_prediction_options, settings_revision
venue = st.selectbox('venue', ['15', '01'])
settings = render_jev_prediction_options(venue, 'test', '2026-12-08', 1)
st.json({'enabled': settings.enabled, 'forecast': settings.use_forecast, 'revision': settings_revision(settings)})
''')
    app.secrets["jev_enabled"] = True
    app.secrets["jev_api_key"] = "secret"
    app.run()
    assert not app.exception
    assert app.radio[0].value == "No"
    before = json.loads(app.json[0].value)
    assert not before["enabled"] and not before["forecast"]
    app.radio[0].set_value("Yes").run()
    after = json.loads(app.json[0].value)
    assert after["enabled"] and after["forecast"]
    assert before["revision"] != after["revision"]
    assert "secret" not in app.json[0].value
    app.selectbox[0].set_value("01").run()
    assert not app.exception and app.radio[0].value == "No"
    assert not json.loads(app.json[0].value)["enabled"]
    app.radio[0].set_value("Yes").run()
    assert json.loads(app.json[0].value)["enabled"]


def test_forecast_failure_keeps_original_prediction_and_never_exposes_provider_body(monkeypatch):
    monkeypatch.setattr(jev, "_download_pdf", lambda *a: (b"%PDF-source", "https://example.test/pdf"))
    monkeypatch.setattr(jev, "extract_pdf_race_context", lambda *a: {
        "comments": {i: "足は普通" for i in range(1, 7)}, "outlook": OUTLOOK,
    })

    def fail(*args, **kwargs):
        raise RuntimeError("secret-provider-body")

    monkeypatch.setattr(jev, "judge_comments", fail)
    source = source_frame()
    lineup = pd.DataFrame({"lane": range(1, 7), "racer_id": range(4001, 4007)})
    result, status = jev.apply_jev_correction(
        source, lineup.assign(race_no=1), "15", date(2026, 12, 8),
        jev.JevSettings(enabled=True, api_key="secret", use_forecast=True), time(10))
    assert result is source and not status["applied"]
    assert "secret-provider-body" not in json.dumps(status)


def test_jev_result_resets_on_venue_race_and_day_changes(monkeypatch, tmp_path):
    import tempfile
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = AppTest.from_string('''
from types import SimpleNamespace
import streamlit as st
from app.jev_ui import render_jev_prediction_options, record_jev_result, render_jev_footer
venue = st.selectbox("場", ["15","24"])
race = st.selectbox("レース", [1, 2])
day = st.selectbox("日", ["2026-12-16", "2026-12-17"])
render_jev_prediction_options(venue, "test", day, race)
if st.button("予測"):
    record_jev_result(SimpleNamespace(venue=venue, venue_code=venue, race_no=race, race_date=day,
                                     jev_status={"message":"見送り"}))
render_jev_footer()
''')
    app.secrets["jev_enabled"] = True
    app.run()
    for index, value in enumerate(["24", 2, "2026-12-17"]):
        app.button[0].click().run()
        app.run()
        assert any("見送り" in caption.value for caption in app.caption)
        app.selectbox[index].set_value(value).run()
        assert not app.exception and "jev_last_result" not in app.session_state
        assert any("未実行" in caption.value for caption in app.caption)


def test_missing_outlook_does_not_invent_relations(monkeypatch):
    monkeypatch.setattr(jev, "_download_pdf", lambda *a: (b"%PDF-source", "source"))
    monkeypatch.setattr(jev, "extract_pdf_race_context", lambda *a: {
        "comments": {i: "足は普通" for i in range(1, 7)}, "outlook": "",
    })
    ratings = {f"boat{i}_{dim}": 0. for i in range(1, 7) for dim in jev.DIMENSIONS}
    monkeypatch.setattr(jev, "judge_comments", lambda *a: (ratings, False, "test"))
    source = source_frame()
    result, status = jev.apply_jev_correction(
        source, pd.DataFrame({"lane": range(1, 7), "racer_id": range(4001, 4007), "race_no": 1}),
        "15", date(2026, 12, 8), jev.JevSettings(enabled=True, api_key="secret", use_forecast=True), time(10))
    assert result is source
    assert not status["forecast_applied"]
    assert "抽出できません" in status["forecast_skip_reason"]


@pytest.mark.parametrize("comment_applied", [False, True])
def test_footer_skips_empty_tables_when_outlook_is_inconclusive(monkeypatch, tmp_path, comment_applied):
    import tempfile
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = AppTest.from_string("""
import streamlit as st
from app.jev_ui import render_jev_footer
render_jev_footer()
""")
    app.session_state["jev_last_result"] = {
        "race": "2026-12-16・12・6R", "applied": comment_applied,
        "forecast_requested": True, "forecast_applied": False,
        "forecast_skip_reason": "主導艇を確定できませんでした",
        "forecast_rules": {"primary": None, "beneficiary": None, "remain": None},
        "ratings": {"outlook_primary": "unknown", **({"boat2_start": 1.} if comment_applied else {})},
    }
    app.run()
    assert not app.exception
    assert not app.get("column")
    assert any("主導艇を確定できませんでした" in caption.value for caption in app.caption)
    if comment_applied:
        assert len(app.dataframe) == 1
        assert app.dataframe[0].value.loc[1, "起こし・ST"] == "良好"
    else:
        assert not app.dataframe
        assert not app.expander


def test_footer_displays_external_outlook_and_grounded_roles(monkeypatch, tmp_path):
    import tempfile
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = AppTest.from_string('''
import streamlit as st
from app.jev_ui import render_jev_footer
st.session_state['jev_last_result'] = {
    'race': '15 / 4R', 'message': '展望補正成功', 'forecast_requested': True, 'applied': True,
    'ratings': {'outlook_primary': 'boat5'},
    'forecast_applied': True, 'outlook': '5号艇が攻め、6号艇が続く。',
    'forecast_rules': {'primary': 5, 'beneficiary': 6, 'remain': None,
                       'evidence': {'primary': '5号艇が攻め、6号艇が続く'}},
}
render_jev_footer()
''')
    app.secrets["jev_enabled"] = True
    app.secrets["jev_api_key"] = "secret"
    app.run()
    assert not app.exception
    assert any("展望補正：適用" in caption.value for caption in app.caption)
    assert len(app.dataframe) == 1
    assert len(app.dataframe[0].value) == 2
    assert app.dataframe[0].value.loc[0, "艇番"] == 5
    assert app.dataframe[0].value.loc[1, "艇番"] == 6
