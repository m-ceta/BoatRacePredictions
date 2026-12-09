"""Shared hypothetical start-timing controls for the prediction UIs."""

import streamlit as st
import pandas as pd


@st.cache_data(show_spinner=False, ttl=300)
def load_st_reference(config_path, venue, race_no, race_date, courses):
    from src.api import preview_today_st

    return preview_today_st(venue, race_no, config_path, race_date, courses)


@st.cache_data(show_spinner=False, ttl=60)
def load_exhibition_st(venue, race_no, race_date):
    from src.live import fetch_boatrace_exhibition_st, normalize_venue_code

    return fetch_boatrace_exhibition_st(race_date, normalize_venue_code(venue), race_no, raise_on_error=True)


def render_st_adjustments(key: str, *, config_path=None, venue=None, race_no=None, race_date=None, courses=None) -> tuple[float | None, ...] | None:
    with st.expander("スタートの早い・遅いを仮定して予測する", expanded=False):
        st.caption("予測に使うSTを入力できます。初期値は平均STです。小さいほど早いスタートです。")
        st.info(
            "平均STは、各選手の同じ場での過去最大15レースの平均値です。"
            "データがなければ、全場の過去最大30レースの平均を使います。"
        )
        reference = {}
        exhibition = {}
        if st.button("ST参考値を再取得", key=f"{key}_refresh_st"):
            load_st_reference.clear()
            load_exhibition_st.clear()
        if venue is not None and race_date is not None and race_no is not None:
            try:
                exhibition = load_exhibition_st(venue, race_no, race_date)
            except Exception as exc:
                exhibition = {}
                st.warning(f"展示STを取得できませんでした：{exc}。アクセス拒否や通信エラーの場合は時間を置いて再取得してください。")
            else:
                if not exhibition:
                    st.caption("展示STは未発表、またはページから読み取れませんでした。公開後に再取得してください。")
        if config_path is not None:
            try:
                with st.spinner("平均STを確認しています..."):
                    preview = load_st_reference(config_path, venue, race_no, race_date, courses)
                reference = preview.set_index("lane")["start_timing"].to_dict()
            except Exception:
                st.caption("平均STを取得できませんでした。入力せずに予測することもできます。")
        revision = repr((courses, tuple(reference.get(lane) for lane in range(1, 7))))
        keys = [f"{key}_{revision}_st_absolute_{lane}" for lane in range(1, 7)]
        if st.button("すべて平均STに戻す", key=f"{key}_reset_st"):
            for lane, widget_key in enumerate(keys, 1):
                normal = reference.get(lane)
                st.session_state[widget_key] = float(normal) if pd.notna(normal) and 0 <= float(normal) <= 1 else None
        columns = st.columns(3)
        values = []
        for lane, widget_key in enumerate(keys, 1):
            with columns[(lane - 1) % 3]:
                normal = reference.get(lane)
                st.caption(f"{lane}号艇の平均ST：{normal:.2f}秒" if pd.notna(normal) else f"{lane}号艇の平均ST：取得できません")
                displayed_st = exhibition.get(lane)
                st.caption(f"展示ST：{displayed_st}秒" if displayed_st is not None else "展示ST：未発表・取得できません")
                available = pd.notna(normal) and 0 <= float(normal) <= 1
                entered = st.number_input(
                    f"{lane}号艇の予測に使うST（秒）", min_value=0.0, max_value=1.0,
                    value=float(normal) if available else None, step=0.01,
                    format="%.2f", key=widget_key,
                )
                changed = entered is not None and (not available or entered != float(normal))
                values.append(float(entered) if changed else None)
                if changed and available:
                    st.caption(f"平均STとの差：{entered - float(normal):+.2f}秒")
                if not available:
                    st.caption("平均STが不明でも入力できます。空欄ならそのまま予測します。")
        st.caption("展示STは参考表示です。入力には自動反映しません。Fはフライング、Lは出遅れを示します。")
        if any(value is not None for value in values):
            st.warning("仮定を置いた参考予測です。指定したSTが実現する確率や、厳密な条件付き的中確率ではありません。")
    return tuple(values) if any(value is not None for value in values) else None


def render_st_comparison(prediction) -> None:
    comparison = getattr(prediction, "st_comparison", None)
    if comparison is None:
        return
    st.info("以下はSTを変更した参考予測です。通常予測との違いを確認してください。")
    st.subheader("スタート条件を変えた結果")
    frame = comparison.sort_values("艇番").rename(columns={"通常ST（秒）": "平均ST（秒）"})
    st.dataframe(frame.style.format({
        "平均ST（秒）": "{:.2f}", "変更後ST（秒）": "{:.2f}",
        "通常の予想順位": "{:.0f}", "変更後の予想順位": "{:.0f}",
    }).set_properties(**{"text-align": "center"}), hide_index=True, use_container_width=True)
