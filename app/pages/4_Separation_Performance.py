"""Separation performance and quality dashboard page."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard_utils import (
    PLOTLY_TEMPLATE,
    configure_page,
    filter_data_sidebar,
    fmt,
    latest_row,
    line_chart,
    load_dashboard_data,
    metric_row,
    page_header,
    quality_status_text,
)


configure_page("Separation Performance")
data = load_dashboard_data()
filtered = filter_data_sidebar(data)
row = latest_row(filtered)

page_header(
    "Separation Performance",
    "Compare feed and permeate quality, rejection, selectivity and lithium recovery.",
)

quality_pass_rate = float(filtered["permeate_quality_pass"].mean() * 100)
metric_row(
    [
        ("Feed contaminant", fmt(row["feed_contaminant_mg_l"], 1, " mg/L"), None),
        ("Permeate contaminant", fmt(row["permeate_contaminant_mg_l"], 2, " mg/L"), None),
        ("Rejection rate", fmt(row["rejection_rate_pct"], 1, "%"), None),
        ("Quality pass rate", fmt(quality_pass_rate, 1, "%"), quality_status_text(quality_pass_rate)),
    ]
)
metric_row(
    [
        ("Selectivity index", fmt(row["selectivity_index"], 1), None),
        ("Lithium recovery", fmt(row["lithium_recovery_pct"], 1, "%"), None),
        ("Recovery rate", fmt(row["recovery_rate_pct"], 1, "%"), None),
        ("Permeate quality", "Pass" if bool(row["permeate_quality_pass"]) else "Fail", None),
    ]
)

left, right = st.columns(2)
with left:
    fig = line_chart(
        filtered,
        ["feed_contaminant_mg_l", "permeate_contaminant_mg_l"],
        "Feed vs Permeate Contaminant Concentration",
        "mg/L",
    )
    fig.add_hline(y=3.8, line_dash="dash", line_color="#b91c1c", annotation_text="Quality limit")
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = line_chart(
        filtered,
        ["rejection_rate_pct", "lithium_recovery_pct"],
        "Rejection and Lithium Recovery",
        "Percent",
    )
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    fig = px.scatter(
        filtered,
        x="feed_ph",
        y="rejection_rate_pct",
        color="anomaly_type",
        template=PLOTLY_TEMPLATE,
        title="pH Sensitivity and Rejection Performance",
        labels={"feed_ph": "Feed pH", "rejection_rate_pct": "Rejection rate (%)"},
        opacity=0.75,
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.scatter(
        filtered,
        x="selectivity_index",
        y="lithium_recovery_pct",
        color="permeate_quality_pass",
        template=PLOTLY_TEMPLATE,
        title="Selectivity and Resource Recovery",
        labels={
            "selectivity_index": "Selectivity index",
            "lithium_recovery_pct": "Lithium recovery (%)",
            "permeate_quality_pass": "Quality pass",
        },
        opacity=0.75,
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

failed_quality = filtered[~filtered["permeate_quality_pass"]]
with st.expander("Quality exceptions", expanded=not failed_quality.empty):
    if failed_quality.empty:
        st.write("No permeate quality failures in the selected period.")
    else:
        st.dataframe(
            failed_quality[
                [
                    "timestamp",
                    "feed_contaminant_mg_l",
                    "permeate_contaminant_mg_l",
                    "rejection_rate_pct",
                    "anomaly_type",
                ]
            ].tail(25),
            use_container_width=True,
        )
