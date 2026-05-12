"""Fouling and cleaning dashboard page."""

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
)


configure_page("Fouling and Cleaning")
data = load_dashboard_data()
filtered = filter_data_sidebar(data)
row = latest_row(filtered)

page_header(
    "Fouling and Cleaning",
    "Track fouling accumulation, permeability loss, backwash/CIP activity and cleaning effectiveness.",
)

cip_count = int(filtered["cip_event"].sum())
cleaning_required_hours = int(filtered["cip_required"].sum())
avg_cleaning_effectiveness = filtered.loc[
    filtered["cleaning_effectiveness_pct"] > 0, "cleaning_effectiveness_pct"
].mean()

metric_row(
    [
        ("Fouling index", fmt(row["fouling_index"], 3), None),
        ("Normalised permeability", fmt(row["normalised_permeability_pct"], 1, "%"), None),
        ("CIP events", cip_count, None),
        ("Cleaning effectiveness", fmt(avg_cleaning_effectiveness if avg_cleaning_effectiveness == avg_cleaning_effectiveness else 0, 1, "%"), None),
    ]
)

left, right = st.columns(2)
with left:
    fig = line_chart(
        filtered,
        ["fouling_index", "fouling_rate"],
        "Fouling Accumulation and Rate",
        "Fouling index / hourly rate",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "fouling_index"), use_container_width=True)

with right:
    fig = line_chart(
        filtered,
        ["normalised_permeability_pct", "transmembrane_pressure_bar"],
        "Permeability Decline and TMP Response",
        "Permeability % / TMP bar",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "normalised_permeability_pct"), use_container_width=True)

left, right = st.columns(2)
with left:
    cleaning_events = filtered[filtered["cleaning_effectiveness_pct"] > 0]
    fig = px.bar(
        cleaning_events,
        x="timestamp",
        y="cleaning_effectiveness_pct",
        color="cip_event",
        template=PLOTLY_TEMPLATE,
        title="Cleaning Event Effectiveness",
        labels={
            "timestamp": "Time",
            "cleaning_effectiveness_pct": "Effectiveness (%)",
            "cip_event": "CIP event",
        },
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.scatter(
        filtered,
        x="feed_suspended_solids_mg_l",
        y="fouling_rate",
        color="backwash_frequency_hr",
        template=PLOTLY_TEMPLATE,
        title="Solids Loading and Fouling Rate",
        labels={
            "feed_suspended_solids_mg_l": "Suspended solids (mg/L)",
            "fouling_rate": "Fouling rate",
            "backwash_frequency_hr": "Backwash frequency (h)",
        },
        opacity=0.75,
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

if cleaning_required_hours:
    st.warning(f"CIP was required for {cleaning_required_hours} hourly records in the selected period.")
else:
    st.success("No CIP-required periods in the selected view.")
