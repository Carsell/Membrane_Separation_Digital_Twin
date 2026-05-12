"""Shared Streamlit helpers for the membrane separation digital twin dashboard."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, MODEL_DIR


PROCESSED_DATA_PATH = DATA_PROCESSED_DIR / "model_ready_membrane_data.csv"
ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_detector.pkl"

PLOTLY_TEMPLATE = "plotly_white"
PRIMARY_COLOR = "#1f77b4"
WARNING_COLOR = "#d97706"
CRITICAL_COLOR = "#b91c1c"
SUCCESS_COLOR = "#15803d"


def configure_page(title: str) -> None:
    """Apply consistent page configuration and lightweight styling."""
    st.set_page_config(page_title=f"{title} | Membrane Digital Twin", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2.4rem;}
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .status-normal {
            border-left: 4px solid #15803d;
            background: #f0fdf4;
            padding: 0.7rem 0.9rem;
            border-radius: 6px;
        }
        .status-warning {
            border-left: 4px solid #d97706;
            background: #fffbeb;
            padding: 0.7rem 0.9rem;
            border-radius: 6px;
        }
        .status-critical {
            border-left: 4px solid #b91c1c;
            background: #fef2f2;
            padding: 0.7rem 0.9rem;
            border-radius: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> pd.DataFrame:
    """Load the processed model-ready dataset and restore readable labels."""
    if not PROCESSED_DATA_PATH.exists():
        st.error("Processed dataset not found. Run `python -m src.feature_engineering` first.")
        st.stop()

    data = pd.read_csv(PROCESSED_DATA_PATH)
    if "timestamp_unix" in data.columns:
        data["timestamp"] = pd.to_datetime(data["timestamp_unix"], unit="s")
    else:
        data["timestamp"] = pd.date_range("2025-01-01", periods=len(data), freq="h")

    data["anomaly_type"] = _decode_one_hot(data, "anomaly_type_", default="normal")
    data["performance_state"] = _decode_one_hot(data, "performance_state_", default="healthy")
    for column in ["permeate_quality_pass", "cip_event", "cip_required", "anomaly_flag"]:
        if column in data.columns:
            data[column] = data[column].astype(bool)

    return data.sort_values("timestamp").reset_index(drop=True)


def _decode_one_hot(data: pd.DataFrame, prefix: str, default: str) -> pd.Series:
    """Decode one-hot encoded columns back into readable labels."""
    columns = [column for column in data.columns if column.startswith(prefix)]
    if not columns:
        return pd.Series(default, index=data.index)

    encoded = data[columns]
    labels = encoded.idxmax(axis=1).str.replace(prefix, "", regex=False)
    has_label = encoded.sum(axis=1) > 0
    return labels.where(has_label, default)


def page_header(title: str, subtitle: str) -> None:
    """Render a consistent dashboard page header."""
    st.title(title)
    st.caption(subtitle)


def filter_data_sidebar(data: pd.DataFrame) -> pd.DataFrame:
    """Add common sidebar controls and return the filtered dataset."""
    st.sidebar.header("View Controls")
    min_day = int(data["operating_day"].min())
    max_day = int(data["operating_day"].max())
    start_day, end_day = st.sidebar.slider(
        "Operating day range",
        min_value=min_day,
        max_value=max_day,
        value=(max(1, max_day - 30), max_day),
    )
    show_only_anomalies = st.sidebar.checkbox("Show anomaly periods only", value=False)

    filtered = data[data["operating_day"].between(start_day, end_day)].copy()
    if show_only_anomalies:
        filtered = filtered[filtered["anomaly_flag"]].copy()
    if filtered.empty:
        st.warning("No records match the selected filters.")
        st.stop()
    return filtered


def latest_row(data: pd.DataFrame) -> pd.Series:
    """Return the latest chronological record."""
    return data.sort_values("timestamp").iloc[-1]


def metric_row(metrics: list[tuple[str, float | int | str, str | None]]) -> None:
    """Render KPI metrics across one row."""
    columns = st.columns(len(metrics))
    for column, (label, value, delta) in zip(columns, metrics):
        column.metric(label, value, delta=delta)


def fmt(value: float, digits: int = 1, suffix: str = "") -> str:
    """Format numeric KPI values for compact display."""
    return f"{value:,.{digits}f}{suffix}"


def status_banner(row: pd.Series) -> None:
    """Highlight the current operating state in plain language."""
    health = float(row["system_health_score"])
    anomaly = bool(row["anomaly_flag"])
    quality_pass = bool(row["permeate_quality_pass"])

    if anomaly or health < 65 or not quality_pass:
        css_class = "status-critical"
        status = "Attention required"
    elif health < 80 or float(row["fouling_index"]) > 0.25:
        css_class = "status-warning"
        status = "Watch condition"
    else:
        css_class = "status-normal"
        status = "Stable operation"

    st.markdown(
        f"""
        <div class="{css_class}">
            <strong>{status}</strong><br>
            Health score {health:.1f}/100. Current state: {row['performance_state']}.
            Anomaly label: {row['anomaly_type']}. Permeate quality:
            {'pass' if quality_pass else 'fail'}.
        </div>
        """,
        unsafe_allow_html=True,
    )


def line_chart(
    data: pd.DataFrame,
    y: str | list[str],
    title: str,
    y_label: str,
    color_discrete_sequence: list[str] | None = None,
) -> go.Figure:
    """Create a clean Plotly time-series chart."""
    fig = px.line(
        data,
        x="timestamp",
        y=y,
        title=title,
        template=PLOTLY_TEMPLATE,
        color_discrete_sequence=color_discrete_sequence,
    )
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text="Metric",
        xaxis_title="Time",
        yaxis_title=y_label,
    )
    return fig


def add_event_markers(fig: go.Figure, data: pd.DataFrame, y_column: str) -> go.Figure:
    """Overlay CIP, cleaning-required and anomaly markers on an existing chart."""
    cip_events = data[data["cip_event"]]
    anomalies = data[data["anomaly_flag"]]
    if not cip_events.empty:
        fig.add_trace(
            go.Scatter(
                x=cip_events["timestamp"],
                y=cip_events[y_column],
                mode="markers",
                name="CIP event",
                marker=dict(color=SUCCESS_COLOR, size=9, symbol="diamond"),
            )
        )
    if not anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies[y_column],
                mode="markers",
                name="Anomaly",
                marker=dict(color=CRITICAL_COLOR, size=7, symbol="x"),
            )
        )
    return fig


def scatter_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    color: str,
    title: str,
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Create a compact Plotly scatter chart."""
    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        title=title,
        template=PLOTLY_TEMPLATE,
        opacity=0.78,
    )
    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis_title=x_label,
        yaxis_title=y_label,
    )
    return fig


def quality_status_text(pass_rate: float) -> str:
    """Return concise quality status text for KPI panels."""
    if pass_rate >= 98:
        return "Excellent"
    if pass_rate >= 95:
        return "Good"
    if pass_rate >= 90:
        return "Watch"
    return "Investigate"


@st.cache_resource(show_spinner=False)
def load_anomaly_model() -> dict | None:
    """Load the saved anomaly detector bundle if it exists."""
    if not ANOMALY_MODEL_PATH.exists():
        return None
    with ANOMALY_MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def add_detected_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """Add Isolation Forest detections when the saved detector is available."""
    bundle = load_anomaly_model()
    enriched = data.copy()
    if bundle is None:
        enriched["detected_anomaly"] = enriched["anomaly_flag"]
        enriched["anomaly_score"] = np.nan
        return enriched

    model = bundle["model"]
    features = bundle["feature_columns"]
    enriched["detected_anomaly"] = model.predict(enriched[features]) == -1
    enriched["anomaly_score"] = -model.decision_function(enriched[features])
    return enriched
