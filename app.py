from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nsw_crash_severity.config import CLASS_ORDER, FEATURES, PROCESSED_DIR, RESULTS_DIR, TARGET, YEAR


st.set_page_config(page_title="NSW Crash Severity", page_icon="Road", layout="wide")


@st.cache_data
def load_csv(name: str, **kwargs: object) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


@st.cache_data
def load_data() -> pd.DataFrame | None:
    path = PROCESSED_DIR / "crash_model_data.parquet"
    return pd.read_parquet(path) if path.exists() else None


def pending_message() -> None:
    st.info("Analysis files are not available yet. Run `python -m nsw_crash_severity.pipeline` from the project root.")


data = load_data()
page = st.sidebar.radio("View", ["Overview", "Data & EDA", "Model Evaluation", "Case Explorer", "Methodology"])

if page == "Overview":
    st.title("NSW Road Crash Severity Classification")
    st.caption("Time-aware, explanatory multi-class modelling using public TfNSW crash data.")
    summary_path = RESULTS_DIR / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    if summary:
        one, two, three = st.columns(3)
        one.metric("Selected model", summary["selected_model"])
        two.metric("2024 macro F1", f"{summary['test_metrics']['macro_f1_zero']:.3f}")
        three.metric("2024 balanced accuracy", f"{summary['test_metrics']['balanced_accuracy']:.3f}")
    else:
        pending_message()
    st.warning("This exploratory model is not an emergency dispatch or triage system. Human judgement and operational protocols remain essential.")

elif page == "Data & EDA":
    st.title("Data & EDA")
    if data is None:
        pending_message()
    else:
        years = st.multiselect("Crash years", sorted(data[YEAR].dropna().unique()), default=sorted(data[YEAR].dropna().unique()))
        filtered = data.loc[data[YEAR].isin(years)]
        distribution = filtered[TARGET].value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("severity").reset_index(name="crashes")
        left, right = st.columns(2)
        left.plotly_chart(px.bar(distribution, x="severity", y="crashes", color="severity", title="Severity distribution"), use_container_width=True)
        missing = load_csv("missingness_report.csv")
        if missing is not None:
            right.plotly_chart(px.bar(missing.sort_values("missing_rate"), x="missing_rate", y="feature", orientation="h", title="Feature missingness"), use_container_width=True)
        yearly = filtered.groupby([YEAR, TARGET]).size().rename("crashes").reset_index()
        st.plotly_chart(px.line(yearly, x=YEAR, y="crashes", color=TARGET, markers=True, title="Severity by crash year"), use_container_width=True)
        st.dataframe(filtered[[YEAR, TARGET, *FEATURES]].head(20), use_container_width=True)

elif page == "Model Evaluation":
    st.title("Model Evaluation")
    validation = load_csv("validation_comparison.csv")
    metrics = load_csv("test_metrics.csv")
    matrix = load_csv("test_confusion_matrix.csv", index_col=0)
    if validation is None or metrics is None:
        pending_message()
    else:
        st.subheader("2023 validation comparison")
        st.plotly_chart(px.bar(validation, x="model", y="macro_f1_zero", color="model", title="Model selection metric"), use_container_width=True)
        st.dataframe(validation, use_container_width=True, hide_index=True)
        st.subheader("Locked 2024 test result")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        if matrix is not None:
            chart = go.Figure(go.Heatmap(z=matrix.values, x=matrix.columns, y=matrix.index, colorscale="Blues"))
            chart.update_layout(title="2024 confusion matrix", xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(chart, use_container_width=True)

elif page == "Case Explorer":
    st.title("Case Explorer")
    if data is None:
        pending_message()
    else:
        years = sorted(data[YEAR].dropna().unique())
        selected_year = st.selectbox("Crash year", years, index=len(years) - 1)
        severity = st.multiselect("Observed severity", CLASS_ORDER, default=CLASS_ORDER)
        subset = data.loc[data[YEAR].eq(selected_year) & data[TARGET].isin(severity)]
        st.caption("Rows are historical observations, not live recommendations or individual case predictions.")
        st.dataframe(subset[[TARGET, *FEATURES]].head(200), use_container_width=True)
        importance = load_csv("permutation_importance.csv")
        if importance is not None:
            st.plotly_chart(px.bar(importance.sort_values("importance_mean"), x="importance_mean", y="feature", orientation="h", title="Training-period permutation importance"), use_container_width=True)

else:
    st.title("Methodology")
    st.markdown(
        """
        **Research question.** Can early-observable road, lighting, location and traffic-unit information support explanatory classification of five crash-severity categories?

        **Time boundary.** Models learn from 2016-2022, compare candidates on 2023, then use 2024 once as a locked final test.

        **Metrics.** Macro F1 includes all five classes and assigns zero to a class that receives no predictions. Balanced accuracy, weighted F1, accuracy and class-level metrics are reported alongside it.

        **Data governance.** The pipeline records source URLs, access time and file hashes. Outcome-style and injury-count fields are excluded from the feature set. The analysis is explanatory only and is not a causal claim or an operational safety system.
        """
    )
