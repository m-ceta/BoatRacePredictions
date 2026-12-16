"""Server-side secrets and small, non-secret Jev status display."""
from hashlib import sha256
from dataclasses import replace
import os
import time

import pandas as pd
import streamlit as st

from src.jev_correction import JevSettings
from src.jev_venues import INDIVIDUAL_ONLY, local_venue_codes
from src.venue_strength import MEASUREMENTS


def read_jev_settings():
    def setting(name, environment, default):
        try:
            value = st.secrets.get(name)
        except Exception:
            value = None
        return value if value is not None else os.getenv(environment, default)

    enabled = str(setting("jev_enabled", "JEV_ENABLED", "false")).lower() in {"true", "1", "yes"}
    try:
        strength = float(setting("jev_strength", "JEV_STRENGTH", ".10"))
    except (TypeError, ValueError):
        strength = float("nan")
    return JevSettings(
        enabled=enabled,
        api_key=str(setting("jev_api_key", "JEV_API_KEY", "")).strip(),
        model=str(setting("jev_model", "JEV_MODEL", "jev-1.14.0")),
        strength=strength,
        local_venues=local_venue_codes(setting("jev_local_venues", "JEV_LOCAL_VENUES", "")),
    )


def settings_revision(settings):
    # Only a digest participates in Streamlit cache keys; never the credential.
    return (settings.enabled, int(time.time() // 60) if settings.enabled else None,
            settings.model, settings.strength,
            settings.use_forecast, settings.forecast_strength, settings.local_venues,
            sha256(settings.api_key.encode()).hexdigest())


def render_jev_prediction_options(venue, key_prefix, race_date, race_no):
    last = st.session_state.get("jev_last_result")
    if last and last.get("race_key") != (race_date, venue, int(race_no)):
        st.session_state.pop("jev_last_result", None)
    settings = read_jev_settings()
    if str(venue) not in {f"{number:02}" for number in range(1, 25)}:
        return replace(settings, enabled=False, use_forecast=False)
    numeric = str(venue) in MEASUREMENTS and str(venue) in settings.local_venues
    selection = st.radio(
        "外部予測を利用しますか？", ["No", "Yes"], index=0,
        horizontal=True, key=f"{key_prefix}_{venue}_external_prediction",
        help="No：通常予測。Yes：対象レースの外部情報で三連単を小幅補正します。",
    )
    use_external = selection == "Yes"
    if use_external:
        if numeric:
            source = "徳山の一周・まわり足タイム" if str(venue) == "18" else "大村のモーター台帳（直近最大3節）"
            st.caption(f"{source}で機力を比較します。Jevには送信せず、6艇分そろわなければ通常予測です。")
        elif str(venue) == "15":
            st.caption("丸亀では公式の前日予想紙を優先します。")
        elif str(venue) in settings.local_venues:
            st.caption(f"場別サイト（{venue}）：有効。場の予想記事・選手コメントを優先し、不足する情報は全国公式で確認します。")
        else:
            reason = ('一括指定 "all" の対象外です。利用許諾を得た場合のみ個別指定してください。'
                      if str(venue) in INDIVIDUAL_ONLY else "この場が取得対象に含まれていません。")
            st.warning(f"場別サイト（{venue}）：無効。全国公式のみを確認します。{reason}")
            st.caption(f'Secretsの先頭（[セクション名] より上）での個別指定例：jev_local_venues = ["{venue}"]')
        if not numeric:
            st.caption("対象レースの情報がなければJevを呼び出さず、通常予測を表示します。")
        if not settings.enabled:
            st.warning("Jev連携が無効です。Secretsの jev_enabled を有効にしてください。今回は通常予測になります。")
        elif not numeric and not settings.api_key:
            st.warning("Jev APIキーが未設定です。今回は通常予測になります。")
    return replace(settings, enabled=settings.enabled and use_external, use_forecast=use_external)


def prediction_matches_selection(prediction, race_date, venue, race_no):
    if (prediction.race_date, prediction.venue_code, prediction.race_no) == (race_date, venue, int(race_no)):
        return True
    st.session_state.pop("jev_last_result", None)
    st.error(f"選択中の{venue}・{race_no}Rと予測結果の対象が異なります。レースを確認して再度予測してください。")
    return False


def record_jev_result(prediction):
    status = getattr(prediction, "jev_status", None) or {}
    st.session_state["jev_last_result"] = {
        **status, "race": f"{prediction.race_date}・{prediction.venue}・{prediction.race_no}R",
        "race_key": (prediction.race_date, prediction.venue_code, prediction.race_no),
    }
    if status.get("applied"):
        frame = prediction.trifecta.sort_values("adjusted_probability", ascending=False).head(20)
        st.session_state["jev_last_result"]["comparison"] = pd.DataFrame({
            "買い目": frame["trifecta"],
            "通常v1 (%)": frame["v1_adjusted_probability"] * 100,
            "外部補正後 (%)": frame["adjusted_probability"] * 100,
        }).to_dict("records")
        st.caption("外部情報による補正を適用しています。Top3的中確率は通常v1（補正前）の参考指標で、補正後のTop3には対応しません。")


def render_jev_footer():
    settings = read_jev_settings()
    configured = "無効" if not settings.enabled else ("有効" if settings.api_key else "有効・キー未設定")
    status = st.session_state.get("jev_last_result")
    with st.container():
        st.markdown("**Jev連携**")
        st.caption(f"Jev連携：{configured}")
        if settings.enabled:
            st.caption(f"全国公式：24場 ／ 丸亀予想紙：有効 ／ 追加の場別サイト：{len(settings.local_venues)}場"
                       f"（うち数値補正：{len(set(settings.local_venues) & MEASUREMENTS.keys())}場）")
        if not status:
            st.caption("補正状況：未実行")
            return
        st.caption(f"直近の予測：{status['race']} ／ {status.get('message', '未実行')}")
        if status.get("venue_source_status"):
            st.caption(status["venue_source_status"])
        for notice in status.get("notices", []):
            st.caption(notice)
        if not status.get("applied"):
            if status.get("forecast_skip_reason"):
                st.caption(f"展望補正：見送り（{status['forecast_skip_reason']}）")
            return
        with st.expander("機力補正の詳細" if status.get("numeric") else "Jev補正の詳細", expanded=False):
            st.write(status.get("message", ""))
            if status.get("cached"):
                st.caption("保存済みの判定を再利用（今回のJev API呼び出しなし）")
            for label, url in status.get("sources", {}).items():
                st.link_button(f"参照した{label}", url)
            for label, url in status.get("checked", {}).items():
                if label not in status.get("sources", {}):
                    st.link_button(f"{label}の掲載状況を確認", url)
            if "comment_count" in status:
                st.caption(f"選手コメント：{status['comment_count']}/6艇")
            if status.get("strength_scores"):
                st.caption("プラスは上方、マイナスは下方への補正材料です。的中確率ではありません。")
                st.dataframe(pd.DataFrame([{"艇番": lane, "機力指標": round(score, 3)}
                                           for lane, score in sorted(status["strength_scores"].items())]), hide_index=True)
            if status.get("forecast_requested"):
                st.caption("展望補正：" + ("適用" if status.get("forecast_applied") else "見送り"))
                if status.get("forecast_skip_reason"):
                    st.caption(status["forecast_skip_reason"])
            if status.get("outlook"):
                st.write("参照した公式の展望")
                st.write(status["outlook"])
            rules = status.get("forecast_rules")
            if status.get("forecast_applied") and rules and rules.get("primary"):
                labels = {"primary": "主導・攻め候補", "beneficiary": "追走・展開利候補", "remain": "内側で残る候補"}
                rows = []
                for role, label in labels.items():
                    if not rules.get(role):
                        continue
                    row = {"役割": label, "艇番": rules[role]}
                    if "evidence" in rules:
                        row["根拠文"] = rules["evidence"].get(role, "確かな根拠なし")
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                if rules.get("conditional_skipped"):
                    st.caption("進入変更などの条件付き記述は、条件を確認できないため補正に使用していません。")
            diagnostics = status.get("diagnostics")
            if diagnostics:
                st.caption(
                    f"PDF抽出：表{diagnostics['table_count']}件 / "
                    f"コメント見出し{diagnostics['comment_header_count']}件 / "
                    f"艇明細{diagnostics['identified_rows']}行 / "
                    f"6艇組{diagnostics['complete_lineups']}件 / "
                    f"完全一致{diagnostics['exact_matches']}件"
                )
                expected = diagnostics["expected_lineup"]
                closest = diagnostics["closest_lineup"]
                st.dataframe(pd.DataFrame([
                    {"艇番": lane, "出走表の登録番号": expected.get(lane, expected.get(str(lane))),
                     "PDF候補の登録番号": closest.get(lane, closest.get(str(lane)))}
                    for lane in range(1, 7)
                ]), hide_index=True)
            ratings = status.get("ratings") or {}
            if any(key.startswith("boat") and value in (-1., 1.) for key, value in ratings.items()):
                labels = {"turn": "出足・回り足", "stretch": "伸び", "start": "起こし・ST"}
                rows = [{"艇番": lane, **{
                    label: {1.: "良好", -1.: "不安あり", 0.: "中立・不明"}.get(
                        ratings.get(f"boat{lane}_{dimension}"), "不明")
                    for dimension, label in labels.items()
                }} for lane in range(1, 7)]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if status.get("comparison"):
                st.caption("補正後の上位20候補と、同じ買い目の補正前確率")
                st.dataframe(pd.DataFrame(status["comparison"]), hide_index=True, use_container_width=True)
            st.caption("補正後確率の校正・精度改善は未検証です。")
