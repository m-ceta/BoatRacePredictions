"""Server-side secrets and small, non-secret Jev status display."""
from hashlib import sha256
import os

import pandas as pd
import streamlit as st

from src.jev_correction import JevSettings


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
    )


def settings_revision(settings):
    # Only a digest participates in Streamlit cache keys; never the credential.
    return (settings.enabled, settings.model, settings.strength,
            sha256(settings.api_key.encode()).hexdigest())


def record_jev_result(prediction):
    status = getattr(prediction, "jev_status", None) or {}
    st.session_state["jev_last_result"] = {
        **status, "race": f"{prediction.race_date}・{prediction.venue}・{prediction.race_no}R",
    }
    if status.get("applied"):
        frame = prediction.trifecta.sort_values("adjusted_probability", ascending=False).head(20)
        st.session_state["jev_last_result"]["comparison"] = pd.DataFrame({
            "買い目": frame["trifecta"],
            "通常v1 (%)": frame["v1_adjusted_probability"] * 100,
            "コメント補正後 (%)": frame["adjusted_probability"] * 100,
        }).to_dict("records")
        st.caption("コメント補正を適用しています。Top3的中確率は通常v1（補正前）の参考指標で、補正後のTop3には対応しません。")


def render_jev_footer():
    settings = read_jev_settings()
    configured = "無効" if not settings.enabled else ("有効（丸亀のみ）" if settings.api_key else "有効・キー未設定")
    status = st.session_state.get("jev_last_result")
    _, corner = st.columns([2, 3])
    with corner:
        st.caption(f"Jev連携：{configured}")
        if not status:
            st.caption("補正状況：未実行")
            return
        st.caption(f"直近の予測：{status['race']} ／ {status.get('message', '未実行')}")
        with st.expander("Jev補正の詳細", expanded=False):
            st.write(status.get("message", ""))
            if status.get("cached"):
                st.caption("保存済みの判定を再利用（今回のJev API呼び出しなし）")
            if status.get("pdf_url"):
                st.link_button("参照した丸亀公式PDF", status["pdf_url"])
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
            if status.get("ratings"):
                labels = {"turn": "出足・回り足", "stretch": "伸び", "start": "起こし・ST"}
                rows = [{"艇番": lane, **{
                    label: {1.: "良好", -1.: "不安あり", 0.: "中立・不明"}.get(
                        status["ratings"].get(f"boat{lane}_{dimension}"), "不明")
                    for dimension, label in labels.items()
                }} for lane in range(1, 7)]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            if status.get("comparison"):
                st.caption("補正後の上位20候補と、同じ買い目の補正前確率")
                st.dataframe(pd.DataFrame(status["comparison"]), hide_index=True)
            st.caption("Jevの判断はコメントの解釈です。補正後確率の校正・精度改善は未検証です。")
