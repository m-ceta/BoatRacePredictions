from datetime import date, datetime, time
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import jev_correction as jev

COMMENTS = {lane: "足は普通" for lane in range(1, 7)}


@pytest.fixture(autouse=True)
def before_start(monkeypatch):
    monkeypatch.setattr(jev, "current_jst_datetime", lambda: datetime(2026, 12, 9, 9))
    monkeypatch.setattr("src.jev_official._official_html", lambda *args: "")


def entries():
    return pd.DataFrame({"lane": range(1, 7), "racer_id": range(4001, 4007), "race_no": 1})


def candidates():
    return pd.DataFrame({
        "trifecta": ["-".join(map(str, p)) for p in itertools.permutations(range(1, 7), 3)],
        "probability": np.full(120, 1 / 120),
        "adjusted_probability": np.full(120, 1 / 120),
        "top3_hit_probability": np.full(120, .5),
        "trifecta_darkhorse_score": np.zeros(120),
        "scenario_line_fit_score": np.zeros(120),
        "race_id": ["R1"] * 120,
    })


def comment_table():
    return [["印", "枠", "登番", "選手名", "選手コメント", "予想"]] + [
        ["", str(lane), str(4000 + lane), "name", "出足は\n良い", "IGNORE_TIPS"]
        for lane in range(1, 7)
    ]


def answer_payload():
    return {"model": "jev-test", "answers": {
        name: {"type": "choice", "choice": "good", "confidence": .9,
               "probabilities": {"good": .9, "normal": .04, "bad": .03, "unknown": .03}}
        for name in jev.build_questions(COMMENTS)
    }}


def test_extract_only_comment_column_and_match_all_six_registration_numbers():
    comments = jev.comments_from_tables([comment_table()], dict(zip(range(1, 7), range(4001, 4007))))
    assert comments == {lane: "出足は良い" for lane in range(1, 7)}
    assert "IGNORE_TIPS" not in json.dumps(comments)


def test_merged_boat_registration_and_name_cells_are_supported():
    table = [["枠 登番 選手名", "選手\nコメント", "予想"]] + [
        [f"{lane}\n{4000 + lane}\nname", "出足は\n良い", "IGNORE_TIPS"]
        for lane in range(1, 7)
    ]
    assert jev.comments_from_tables([table], dict(zip(range(1, 7), range(4001, 4007)))) == {
        lane: "出足は良い" for lane in range(1, 7)
    }


def test_header_and_details_can_be_split_into_separate_pdf_tables():
    table = comment_table()
    tables = [table[:1], table[1:4], table[4:]]
    result = jev.comments_from_tables(tables, dict(zip(range(1, 7), range(4001, 4007))))
    assert len(result) == 6


def test_pdf_failure_diagnostics_distinguish_missing_headers_and_wrong_lineup():
    expected = dict(zip(range(1, 7), range(4001, 4007)))
    with pytest.raises(jev.JevUnavailable) as missing:
        jev.comments_from_tables([], expected)
    assert missing.value.diagnostics["comment_header_count"] == 0
    assert "見出し" in str(missing.value)
    table = comment_table()
    table[1][2] = "4999"
    with pytest.raises(jev.JevUnavailable) as mismatch:
        jev.comments_from_tables([table], expected)
    assert mismatch.value.diagnostics["matched_boats"] == 5
    assert mismatch.value.diagnostics["closest_lineup"][1] == 4999
    assert "最大5/6艇一致" in str(mismatch.value)


def test_table_width_changes_do_not_reuse_the_wrong_comment_column():
    table = comment_table()
    # A different table layout is not enough evidence to infer a comment column.
    changed = [row[:4] + ["IGNORE_TIPS", "", ""] for row in table[1:]]
    with pytest.raises(jev.JevUnavailable):
        jev.comments_from_tables([table[:1], changed], dict(zip(range(1, 7), range(4001, 4007))))


def test_out_of_order_or_duplicate_boats_cannot_make_a_complete_lineup():
    table = comment_table()
    table.insert(3, table[2].copy())
    with pytest.raises(jev.JevUnavailable):
        jev.comments_from_tables([table], dict(zip(range(1, 7), range(4001, 4007))))


@pytest.mark.parametrize("case", ["wrong_id", "ambiguous", "long_comment", "missing_header"])
def test_ambiguous_or_untrusted_pdf_rows_are_not_used(case):
    table = comment_table()
    tables = [table]
    if case == "wrong_id":
        table[2][2] = "4999"
    elif case == "ambiguous":
        tables = [table, table]
    elif case == "long_comment":
        table[1][4] = "x" * 1201
    else:
        table[0][4] = "other"
    with pytest.raises(jev.JevUnavailable):
        jev.comments_from_tables(tables, dict(zip(range(1, 7), range(4001, 4007))))


def test_answer_certainty_is_not_interpreted_as_winning_probability():
    payload = answer_payload()
    payload["answers"]["boat1_turn"]["confidence"] = .1
    payload["answers"]["boat2_turn"].update(choice="unknown")
    ratings = jev.validate_answers(payload, jev.build_questions(COMMENTS))
    assert ratings["boat1_turn"] == 0
    assert ratings["boat2_turn"] == 0
    assert ratings["boat3_turn"] == 1


@pytest.mark.parametrize("case", ["missing", "nan", "probability_sum", "confidence"])
def test_malformed_answers_are_rejected(case):
    payload = answer_payload()
    answer = payload["answers"]["boat1_turn"]
    if case == "missing":
        del payload["answers"]["boat1_turn"]
    elif case == "nan":
        answer["probabilities"]["good"] = float("nan")
    elif case == "probability_sum":
        answer["probabilities"]["good"] = .1
    else:
        answer["confidence"] = 1.1
    with pytest.raises(jev.JevUnavailable):
        jev.validate_answers(payload, jev.build_questions(COMMENTS))


def ratings():
    return {f"boat{lane}_{dim}": (1. if lane == 1 else -1.)
            for lane in range(1, 7) for dim in jev.DIMENSIONS}


def test_bounded_correction_normalizes_full_120_without_mutating_v1():
    original = candidates()
    before = original.copy(deep=True)
    result = jev.correct_probabilities(original, ratings(), .1)
    pd.testing.assert_frame_equal(original, before)
    assert result.adjusted_probability.sum() == pytest.approx(1.)
    assert result.jev_correction_factor.between(.9, 1.1).all()
    np.testing.assert_array_equal(result.v1_adjusted_probability, original.adjusted_probability)
    np.testing.assert_array_equal(result.top3_hit_probability, original.top3_hit_probability)
    assert result.loc[result.trifecta.str.startswith("1-"), "adjusted_probability"].mean() > 1 / 120
    with pytest.raises(jev.JevUnavailable):
        jev.correct_probabilities(original.head(20), ratings(), .1)


@pytest.mark.parametrize("enabled,key,venue,state", [
    (False, "secret", "15", "disabled"),
    (True, "secret", "25", "not_applicable"),
    (True, "", "15", "missing_key"),
])
def test_disabled_or_out_of_scope_never_accesses_network(monkeypatch, enabled, key, venue, state):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network request")
    monkeypatch.setattr(jev, "_download_pdf", forbidden)
    frame = candidates()
    result, status = jev.apply_jev_correction(
        frame, entries(), venue, date(2026, 12, 9), jev.JevSettings(enabled=enabled, api_key=key))
    assert result is frame
    assert status["state"] == state


def test_apply_success_and_safe_failure(monkeypatch):
    monkeypatch.setattr(jev, "_download_pdf", lambda *a: (b"%PDF-test", "https://example.test/source"))
    monkeypatch.setattr(jev, "extract_pdf_comments", lambda *a: {i: "comment" for i in range(1, 7)})
    monkeypatch.setattr(jev, "judge_comments", lambda *a: (ratings(), False, "jev-test"))
    frame = candidates()
    settings = jev.JevSettings(enabled=True, api_key="hidden-secret")
    result, status = jev.apply_jev_correction(frame, entries(), "15", date(2026, 12, 9), settings, time(10))
    assert status["applied"]
    assert status["state"] == "applied"
    assert result.adjusted_probability.sum() == pytest.approx(1)

    def fail(*args):
        raise RuntimeError("hidden-secret")
    monkeypatch.setattr(jev, "judge_comments", fail)
    result, status = jev.apply_jev_correction(frame, entries(), "15", date(2026, 12, 9), settings, time(10))
    assert result is frame
    assert not status["applied"]
    assert "hidden-secret" not in json.dumps(status)


def test_provider_request_cache_and_daily_limit(monkeypatch, tmp_path):
    posts = []
    def post(url, **kwargs):
        posts.append((url, kwargs))
        return SimpleNamespace(status_code=200, json=answer_payload)
    monkeypatch.setattr(jev.requests, "post", post)
    monkeypatch.setattr(jev, "_LAST_CALL", 0.)
    settings = jev.JevSettings(enabled=True, api_key="hidden-secret", cache_dir=tmp_path, daily_limit=1)
    comments = {lane: "出足は良い" for lane in range(1, 7)}
    first, cached, _ = jev.judge_comments(comments, settings, "pdfhash", {})
    assert not cached
    second, cached, _ = jev.judge_comments(comments, settings, "pdfhash", {})
    assert cached and first == second and len(posts) == 1
    url, kwargs = posts[0]
    assert url == "https://api.typesafe.ai/v1/systemone"
    assert len(kwargs["json"]["questions"]) == 18
    assert kwargs["headers"]["Authorization"] == "Bearer hidden-secret"
    assert not kwargs["allow_redirects"]
    assert all("hidden-secret" not in path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    with pytest.raises(jev.JevUnavailable):
        jev.judge_comments(comments, settings, "different-pdf", {})
    assert len(posts) == 1


def test_missing_pdf_dependency_is_identified_without_exposing_exception_body(monkeypatch):
    monkeypatch.setattr(jev, "_download_pdf", lambda *a: (b"%PDF-test", "source"))

    def missing(*args):
        raise ModuleNotFoundError("hidden-secret", name="pdfplumber")

    monkeypatch.setattr(jev, "extract_pdf_comments", missing)
    original = candidates()
    result, status = jev.apply_jev_correction(
        original, entries(), "15", date(2026, 12, 9),
        jev.JevSettings(enabled=True, api_key="hidden-secret"), time(10))
    assert result is original
    assert status["state"] == "missing_dependency"
    assert "pdfplumber" in status["message"]
    assert "hidden-secret" not in json.dumps(status)


def test_ui_settings_prefer_secrets_and_do_not_expose_key(monkeypatch):
    from app import jev_ui
    monkeypatch.setenv("JEV_API_KEY", "environment-secret")
    monkeypatch.setattr(jev_ui.st, "secrets", {"jev_api_key": "hidden-secret", "jev_enabled": True})
    settings = jev_ui.read_jev_settings()
    assert settings.enabled and settings.api_key == "hidden-secret"
    assert "hidden-secret" not in repr(settings)
    assert "hidden-secret" not in repr(jev_ui.settings_revision(settings))


def test_expected_value_uses_comment_corrected_probability():
    from src.live import attach_odds_and_value
    corrected = jev.correct_probabilities(candidates(), ratings(), .1)
    frame = attach_odds_and_value(corrected, {ticket: 20. for ticket in corrected.trifecta})
    np.testing.assert_allclose(frame.expected_value, frame.adjusted_probability * 20)


def test_footer_shows_state_and_comparison_without_credentials(monkeypatch, tmp_path):
    import tempfile
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app = AppTest.from_string('''
import streamlit as st
from app.jev_ui import render_jev_footer
st.session_state['jev_last_result'] = {
    'race': '2026-12-09 / 15 / 1R', 'message': '補正成功', 'applied': True,
    'ratings': {'boat1_turn': 1.0},
    'comparison': [{'買い目': '1-2-3', '通常v1 (%)': 5., 'コメント補正後 (%)': 5.1}],
}
render_jev_footer()
''')
    app.secrets['jev_enabled'] = True
    app.secrets['jev_api_key'] = 'hidden-secret'
    app.run()
    assert not app.exception
    captions = [caption.value for caption in app.caption]
    assert any('Jev連携：有効' in caption for caption in captions)
    assert any('補正成功' in caption for caption in captions)
    assert all('hidden-secret' not in caption for caption in captions)
    assert len(app.dataframe) == 2
    assert 'コメント補正後 (%)' in app.dataframe[1].value


@pytest.mark.parametrize("applied", [False, True])
def test_live_pipeline_corrects_before_odds_without_reusing_purchase_calibration(monkeypatch, applied):
    from src import live

    lineup = entries().assign(race_id="20261209_15_01", race_no=1, course=range(1, 7), start_timing=.16)
    monkeypatch.setattr(live, "fetch_mbrace_program_text", lambda *a: "program")
    monkeypatch.setattr(live, "fetch_boatrace_race_title", lambda *a: "race")
    monkeypatch.setattr(live, "parse_entry_text", lambda *a: [
        SimpleNamespace(to_dict=lambda row=row: row) for row in lineup.to_dict("records")])
    monkeypatch.setattr(live, "build_live_feature_frame", lambda *a: lineup)
    monkeypatch.setattr(live, "predict_race_order", lambda **kw: lineup.assign(
        predicted_rank=range(1, 7), win_probability_like=.2))
    monkeypatch.setattr(live, "predict_trifecta_probabilities", lambda **kw: candidates())
    for name in ("attach_top12_confidence_columns", "apply_top12_probability_adjustment_table",
                 "attach_top3_confidence_columns", "attach_boat_top1_confidence_columns",
                 "attach_top3_hit_probability_columns", "attach_in_course_probability_columns"):
        monkeypatch.setattr(live, name, lambda frame, *a, **kw: frame)
    monkeypatch.setattr(jev, "apply_jev_correction", lambda frame, *a: (
        jev.correct_probabilities(frame, ratings(), .1) if applied else frame,
        {"enabled": applied, "applied": applied, "state": "applied" if applied else "disabled"}))
    monkeypatch.setattr(live, "fetch_boatrace_trifecta_odds", lambda *a: {
        ticket: 20. for ticket in candidates().trifecta})
    bundle = SimpleNamespace(models={}, feature_columns=[], ensemble_weights={},
                             trifecta_calibrator=None, classifier_models={},
                             probability_adjustment_table=None, top3_hit_probability_model=None)
    prediction = live.predict_today_race(
        bundle, "15", 1, date(2026, 12, 9), history_df=pd.DataFrame(),
        jev_settings=jev.JevSettings(enabled=applied))
    np.testing.assert_allclose(prediction.odds.expected_value, prediction.odds.adjusted_probability * 20)
    assert prediction.jev_status["applied"] == applied
    if applied:
        assert prediction.odds.recommended_bet_amount.eq(0).all()
        assert prediction.odds.buy_decision_source.eq("jev_uncalibrated").all()
    else:
        assert prediction.odds.recommended_bet_amount.gt(0).any()


def test_pdf_extractor_uses_only_tables_and_rejects_non_pdf(monkeypatch):
    import pdfplumber
    from contextlib import nullcontext

    clean_page = SimpleNamespace(extract_tables=lambda: [comment_table()])
    pdf = SimpleNamespace(pages=[SimpleNamespace(dedupe_chars=lambda: clean_page)])
    monkeypatch.setattr(pdfplumber, "open", lambda data: nullcontext(pdf))
    result = jev.extract_pdf_comments(b"%PDF-fixture", dict(zip(range(1, 7), range(4001, 4007))))
    assert len(result) == 6
    with pytest.raises(jev.JevUnavailable):
        jev.extract_pdf_comments(b"<html>forbidden</html>", {})


def test_pdf_overprinted_bold_headers_are_deduplicated_before_table_extraction(monkeypatch):
    import pdfplumber
    from contextlib import nullcontext

    raw_table = comment_table()
    raw_table[0][4] = "選選手手ココメメンントト"
    clean_table = comment_table()
    # Legitimately repeated comment text must remain unchanged.
    clean_table[1][4] = "いい足。まだまだ調整する。"
    calls = []

    def deduplicate():
        calls.append("deduplicate")
        return SimpleNamespace(extract_tables=lambda: [clean_table])

    page = SimpleNamespace(extract_tables=lambda: [raw_table], dedupe_chars=deduplicate)
    monkeypatch.setattr(pdfplumber, "open", lambda _: nullcontext(SimpleNamespace(pages=[page])))
    result = jev.extract_pdf_comments(b"%PDF-fixture", dict(zip(range(1, 7), range(4001, 4007))))
    assert calls == ["deduplicate"]
    assert result[1] == "いい足。まだまだ調整する。"
