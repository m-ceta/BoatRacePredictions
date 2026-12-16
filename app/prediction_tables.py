"""Shared presentation for prediction tables in both Streamlit apps."""
import pandas as pd
import streamlit as st


def inject_table_style() -> None:
    st.markdown(
        """
<style>
div[data-testid="stExpander"] details {
  border: 1px solid var(--primary-color, #2563eb);
  border-radius: 0.6rem;
}
div[data-testid="stExpander"] summary {
  background-color: var(--secondary-background-color, #f0f2f6);
  border-radius: 0.6rem;
  cursor: pointer;
  padding: 0.8rem 1rem;
}
div[data-testid="stExpander"] summary:hover {
  outline: 2px solid var(--primary-color, #2563eb);
  outline-offset: -2px;
}
div[data-testid="stExpander"] summary p {
  font-weight: 600;
}

div[data-testid="stDataFrame"] [role="gridcell"],
div[data-testid="stDataFrame"] [role="columnheader"] {
  font-size: 1rem;
  justify-content: center;
  text-align: center;
}
div[data-testid="stDataFrame"] [role="gridcell"] > div,
div[data-testid="stDataFrame"] [role="columnheader"] > div {
  justify-content: center;
  text-align: center;
}
.centered-dataframe {
  max-width: 100%;
  overflow-x: auto;
}
.centered-dataframe table {
  width: 100%;
  border-collapse: collapse;
}
.centered-dataframe th,
.centered-dataframe td {
  font-size: 1rem;
  padding: 0.45rem 0.6rem;
  text-align: center !important;
  vertical-align: middle !important;
}
.centered-dataframe th {
  font-weight: 700;
}
@media (max-width: 768px) {
  .centered-dataframe table {
    table-layout: auto;
    border-collapse: separate;
    border-spacing: 0;
  }
  .centered-dataframe th,
  .centered-dataframe td {
    font-size: 0.8125rem;
    padding: 0.35rem 0.3rem;
    white-space: nowrap;
    line-height: 1.4;
  }
  .ranking-table :is(th, td):first-child {
    position: sticky;
    left: 0;
    z-index: 1;
    background-color: var(--st-background-color, var(--background-color, Canvas));
    box-shadow: 1px 0 0 rgba(128, 128, 128, 0.35);
  }
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_centered_prediction_table(
    frame: pd.DataFrame,
    *,
    ranking: bool = False,
    formats: dict[str, str] | None = None,
    bars: dict[str, tuple[float, float, str]] | None = None,
) -> None:
    styler = frame.style.hide(axis="index").format(formats or {}, na_rep="-")
    for column, (min_value, max_value, color) in (bars or {}).items():
        if column in frame.columns:
            styler = styler.bar(subset=[column], vmin=min_value, vmax=max_value, color=color)
    classes = "centered-dataframe ranking-table" if ranking else "centered-dataframe"
    st.markdown(f'<div class="{classes}">{styler.to_html()}</div>', unsafe_allow_html=True)
