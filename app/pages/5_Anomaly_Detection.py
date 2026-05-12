"""Anomaly detection dashboard page."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard_utils import (
    PLOTLY_TEMPLATE,
    add_detected_anomalies,
    configure_page,
    filter_data_sidebar,
    fmt,
    line_chart,
    load_dashboard_data,
    metric_row,
    page_header,
)


configure_page("Anomaly Detection")
data = add_detected_anomalies(load_dashboard_data())
filtered = filter_data_sidebar(data)

page_header(
    "Anomaly Detection",
    "Review synthetic anomaly labels, Isolation Forest detections and process signatures.",
)

y_true = filtered["anomaly_flag"].astype(int)
y_pred = filtered["detected_anomaly"].astype(int)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
matrix = confusion_matrix(y_true, y_pred).astype(int).tolist()

metric_row(
    [
        ("Synthetic anomaly hours", int(filtered["anomaly_flag"].sum()), None),
        ("Detected anomaly hours", int(filtered["detected_anomaly"].sum()), None),
        ("Precision", fmt(precision, 2), None),
        ("F1-score", fmt(f1, 2), None),
    ]
)

left, right = st.columns([1, 1])
with left:
    counts = filtered.loc[filtered["anomaly_type"] != "normal", "anomaly_type"].value_counts().reset_index()
    counts.columns = ["Anomaly type", "Hours"]
    fig = px.bar(
        counts,
        x="Hours",
        y="Anomaly type",
        orientation="h",
        template=PLOTLY_TEMPLATE,
        title="Anomaly Count by Type",
        color="Anomaly type",
    )
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.imshow(
        matrix,
        text_auto=True,
        template=PLOTLY_TEMPLATE,
        title="Detection Confusion Matrix",
        labels=dict(x="Detected", y="Synthetic label", color="Hours"),
        x=["Normal", "Anomaly"],
        y=["Normal", "Anomaly"],
        color_continuous_scale="Blues",
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Recall: {recall:.2f}. The unsupervised model is an early-warning screen, not a perfect classifier.")

fig = line_chart(
    filtered,
    ["system_health_score", "anomaly_score"],
    "Anomaly Timeline and Health Score",
    "Health score / anomaly score",
)
detected = filtered[filtered["detected_anomaly"]]
if not detected.empty:
    fig.add_scatter(
        x=detected["timestamp"],
        y=detected["system_health_score"],
        mode="markers",
        name="Detected anomaly",
        marker=dict(color="#b91c1c", size=7, symbol="x"),
    )
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    fig = line_chart(
        filtered,
        ["transmembrane_pressure_bar", "membrane_flux_lmh"],
        "TMP and Flux During Anomaly Periods",
        "TMP bar / LMH",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = line_chart(
        filtered,
        ["normalised_permeability_pct", "fouling_index"],
        "Permeability Decline and Fouling",
        "Percent / fouling index",
    )
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Recent abnormal operating states", expanded=True):
    abnormal = filtered[filtered["anomaly_flag"] | filtered["detected_anomaly"]]
    if abnormal.empty:
        st.write("No abnormal states in the selected period.")
    else:
        st.dataframe(
            abnormal[
                [
                    "timestamp",
                    "anomaly_type",
                    "detected_anomaly",
                    "membrane_flux_lmh",
                    "transmembrane_pressure_bar",
                    "normalised_permeability_pct",
                    "selectivity_index",
                    "system_health_score",
                ]
            ].tail(40),
            use_container_width=True,
        )
