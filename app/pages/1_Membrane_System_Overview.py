"""Membrane system overview page."""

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
    add_event_markers,
    configure_page,
    filter_data_sidebar,
    fmt,
    latest_row,
    line_chart,
    load_dashboard_data,
    metric_row,
    page_header,
    status_banner,
)


configure_page("Membrane System Overview")
data = load_dashboard_data()
filtered = filter_data_sidebar(data)
row = latest_row(filtered)

page_header(
    "Membrane System Overview",
    "A high-level view of productivity, pressure, fouling, quality, energy and system health.",
)
status_banner(row)

metric_row(
    [
        ("Membrane flux", fmt(row["membrane_flux_lmh"], 1, " LMH"), None),
        ("TMP", fmt(row["transmembrane_pressure_bar"], 2, " bar"), None),
        ("Permeability", fmt(row["permeability_lmh_bar"], 1, " LMH/bar"), None),
        ("Fouling index", fmt(row["fouling_index"], 3), None),
    ]
)
metric_row(
    [
        ("Recovery rate", fmt(row["recovery_rate_pct"], 1, "%"), None),
        ("Specific energy", fmt(row["specific_energy_kwh_m3"], 2, " kWh/m3"), None),
        ("Operating cost", fmt(row["operating_cost_gbp_hr"], 2, " GBP/h"), None),
        ("Health score", fmt(row["system_health_score"], 1, "/100"), None),
    ]
)

left, right = st.columns(2)
with left:
    fig = line_chart(
        filtered,
        ["membrane_flux_lmh", "transmembrane_pressure_bar"],
        "Flux and Transmembrane Pressure",
        "Flux LMH / TMP bar",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "transmembrane_pressure_bar"), use_container_width=True)

with right:
    fig = line_chart(
        filtered,
        ["normalised_permeability_pct", "system_health_score"],
        "Membrane Condition",
        "Percent / score",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "system_health_score"), use_container_width=True)

left, right = st.columns(2)
with left:
    fig = px.scatter(
        filtered,
        x="feed_turbidity_ntu",
        y="fouling_index",
        color="anomaly_type",
        template=PLOTLY_TEMPLATE,
        title="Feed Turbidity vs Fouling",
        labels={
            "feed_turbidity_ntu": "Feed turbidity (NTU)",
            "fouling_index": "Fouling index",
            "anomaly_type": "Anomaly type",
        },
        opacity=0.75,
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.scatter(
        filtered,
        x="specific_energy_kwh_m3",
        y="operating_cost_gbp_hr",
        color="performance_state",
        template=PLOTLY_TEMPLATE,
        title="Energy Intensity and Operating Cost",
        labels={
            "specific_energy_kwh_m3": "Specific energy (kWh/m3)",
            "operating_cost_gbp_hr": "Operating cost (GBP/h)",
            "performance_state": "State",
        },
        opacity=0.75,
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Recruiter-friendly summary", expanded=False):
    st.write(
        "This page frames the digital twin as an operations dashboard: it links feed quality, membrane pressure, "
        "fouling, energy use and quality risk into a small set of interpretable KPIs."
    )
