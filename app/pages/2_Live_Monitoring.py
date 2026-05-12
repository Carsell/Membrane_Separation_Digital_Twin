"""Live monitoring and prediction scenario page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard_utils import (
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
from src.membrane_simulation import estimate_flux, estimate_rejection_rate


configure_page("Live Monitoring")
data = load_dashboard_data()
filtered = filter_data_sidebar(data)
row = latest_row(filtered)

page_header(
    "Live Monitoring",
    "Replay hourly synthetic process data and test simple operating scenarios.",
)
status_banner(row)

metric_row(
    [
        ("Latest flux", fmt(row["membrane_flux_lmh"], 1, " LMH"), None),
        ("Latest TMP", fmt(row["transmembrane_pressure_bar"], 2, " bar"), None),
        ("Pump speed", fmt(row["pump_speed_pct"], 1, "%"), None),
        ("Feed turbidity", fmt(row["feed_turbidity_ntu"], 1, " NTU"), None),
    ]
)

left, right = st.columns(2)
with left:
    fig = line_chart(
        filtered,
        ["membrane_flux_lmh", "permeability_lmh_bar"],
        "Flux and Permeability Trend",
        "LMH / LMH/bar",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "membrane_flux_lmh"), use_container_width=True)

with right:
    fig = line_chart(
        filtered,
        ["transmembrane_pressure_bar", "specific_energy_kwh_m3"],
        "Pressure and Energy Trend",
        "TMP bar / kWh per m3",
    )
    st.plotly_chart(add_event_markers(fig, filtered, "transmembrane_pressure_bar"), use_container_width=True)

st.subheader("Prediction Scenario")
st.write(
    "Adjust pressure, permeability and pH to see how a simple membrane surrogate changes expected flux and quality."
)

col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    scenario_tmp = st.slider(
        "Scenario TMP (bar)",
        min_value=0.5,
        max_value=5.5,
        value=float(row["transmembrane_pressure_bar"]),
        step=0.05,
    )
with col_b:
    scenario_perm = st.slider(
        "Scenario permeability (LMH/bar)",
        min_value=20.0,
        max_value=65.0,
        value=float(row["permeability_lmh_bar"]),
        step=0.5,
    )
with col_c:
    scenario_fouling = st.slider(
        "Scenario fouling index",
        min_value=0.0,
        max_value=0.8,
        value=float(row["fouling_index"]),
        step=0.01,
    )
with col_d:
    scenario_ph = st.slider(
        "Scenario feed pH",
        min_value=6.0,
        max_value=9.0,
        value=float(row["feed_ph"]),
        step=0.05,
    )

predicted_flux = estimate_flux(
    permeability=scenario_perm,
    transmembrane_pressure=scenario_tmp,
    osmotic_pressure_bar=float(row["feed_salinity_mg_l"]) / 65_000,
    concentration_polarisation_factor=min(0.28, scenario_fouling * 0.22),
)
predicted_rejection = estimate_rejection_rate(
    base_rejection_pct=96.8,
    fouling_index=scenario_fouling,
    transmembrane_pressure_bar=scenario_tmp,
    feed_ph=scenario_ph,
)
predicted_contaminant = float(row["feed_contaminant_mg_l"]) * (1 - predicted_rejection / 100)

metric_row(
    [
        ("Predicted flux", fmt(predicted_flux, 1, " LMH"), None),
        ("Predicted rejection", fmt(predicted_rejection, 1, "%"), None),
        ("Predicted permeate contaminant", fmt(predicted_contaminant, 2, " mg/L"), None),
        ("Quality status", "Pass" if predicted_contaminant <= 3.8 else "Watch", None),
    ]
)
