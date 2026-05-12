"""Optimisation dashboard page."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard_utils import (
    configure_page,
    fmt,
    latest_row,
    load_dashboard_data,
    metric_row,
    page_header,
)
from src.optimisation import optimise_operating_conditions


configure_page("Optimisation")
data = load_dashboard_data()
row = latest_row(data)

page_header(
    "Optimisation",
    "Recommend lower-cost operating conditions while protecting flux, TMP, permeability and permeate quality.",
)

st.info(
    "The optimiser uses transparent engineering surrogate calculations with constrained numerical search. "
    "It is designed for decision support and portfolio demonstration, not automatic plant control."
)

with st.form("optimisation_form"):
    st.subheader("Current Feed and Membrane State")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        feed_flow_m3h = st.number_input("Feed flow (m3/h)", value=float(row["feed_flow_m3h"]), min_value=1.0)
        feed_temperature_c = st.number_input("Feed temperature (C)", value=float(row["feed_temperature_c"]))
        feed_ph = st.number_input("Feed pH", value=float(row["feed_ph"]), min_value=0.1, max_value=13.9)
    with c2:
        feed_conductivity_us_cm = st.number_input(
            "Feed conductivity (uS/cm)",
            value=float(row["feed_conductivity_us_cm"]),
            min_value=1.0,
        )
        feed_turbidity_ntu = st.number_input("Feed turbidity (NTU)", value=float(row["feed_turbidity_ntu"]), min_value=0.1)
        feed_suspended_solids_mg_l = st.number_input(
            "Suspended solids (mg/L)",
            value=float(row["feed_suspended_solids_mg_l"]),
            min_value=0.1,
        )
    with c3:
        feed_contaminant_mg_l = st.number_input(
            "Feed contaminant (mg/L)",
            value=float(row["feed_contaminant_mg_l"]),
            min_value=0.1,
        )
        current_fouling_index = st.number_input(
            "Current fouling index",
            value=float(row["fouling_index"]),
            min_value=0.0,
            max_value=1.0,
        )
        current_normalised_permeability_pct = st.number_input(
            "Current normalised permeability (%)",
            value=float(row["normalised_permeability_pct"]),
            min_value=1.0,
        )
    with c4:
        current_pump_speed_pct = st.number_input(
            "Current pump speed (%)",
            value=float(row["pump_speed_pct"]),
            min_value=1.0,
            max_value=100.0,
        )
        current_crossflow_velocity_ms = st.number_input(
            "Current crossflow velocity (m/s)",
            value=float(row["crossflow_velocity_ms"]),
            min_value=0.1,
        )
        current_recovery_rate_pct = st.number_input(
            "Current recovery rate (%)",
            value=float(row["recovery_rate_pct"]),
            min_value=1.0,
            max_value=99.0,
        )

    st.subheader("Operating Constraints")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        minimum_flux_lmh = st.number_input("Minimum flux (LMH)", value=28.0, min_value=1.0)
    with c2:
        max_tmp_bar = st.number_input("Maximum TMP (bar)", value=3.0, min_value=0.5)
    with c3:
        minimum_permeability_pct = st.number_input("Minimum permeability (%)", value=70.0, min_value=1.0)
    with c4:
        max_permeate_contaminant_mg_l = st.number_input(
            "Maximum permeate contaminant (mg/L)",
            value=3.8,
            min_value=0.1,
        )

    submitted = st.form_submit_button("Run optimisation")

if submitted:
    result = optimise_operating_conditions(
        feed_flow_m3h=feed_flow_m3h,
        feed_temperature_c=feed_temperature_c,
        feed_ph=feed_ph,
        feed_conductivity_us_cm=feed_conductivity_us_cm,
        feed_turbidity_ntu=feed_turbidity_ntu,
        feed_suspended_solids_mg_l=feed_suspended_solids_mg_l,
        feed_contaminant_mg_l=feed_contaminant_mg_l,
        current_pump_speed_pct=current_pump_speed_pct,
        current_crossflow_velocity_ms=current_crossflow_velocity_ms,
        current_recovery_rate_pct=current_recovery_rate_pct,
        current_fouling_index=current_fouling_index,
        current_transmembrane_pressure_bar=float(row["transmembrane_pressure_bar"]),
        current_normalised_permeability_pct=current_normalised_permeability_pct,
        minimum_flux_lmh=minimum_flux_lmh,
        max_tmp_bar=max_tmp_bar,
        minimum_permeability_pct=minimum_permeability_pct,
        max_permeate_contaminant_mg_l=max_permeate_contaminant_mg_l,
    )
else:
    result = optimise_operating_conditions(
        feed_flow_m3h=float(row["feed_flow_m3h"]),
        feed_temperature_c=float(row["feed_temperature_c"]),
        feed_ph=float(row["feed_ph"]),
        feed_conductivity_us_cm=float(row["feed_conductivity_us_cm"]),
        feed_turbidity_ntu=float(row["feed_turbidity_ntu"]),
        feed_suspended_solids_mg_l=float(row["feed_suspended_solids_mg_l"]),
        feed_contaminant_mg_l=float(row["feed_contaminant_mg_l"]),
        current_pump_speed_pct=float(row["pump_speed_pct"]),
        current_crossflow_velocity_ms=float(row["crossflow_velocity_ms"]),
        current_recovery_rate_pct=float(row["recovery_rate_pct"]),
        current_fouling_index=float(row["fouling_index"]),
        current_transmembrane_pressure_bar=float(row["transmembrane_pressure_bar"]),
        current_normalised_permeability_pct=float(row["normalised_permeability_pct"]),
    )

st.subheader("Recommended Operating Conditions")
metric_row(
    [
        ("Pump speed", fmt(result["recommended_pump_speed_pct"], 1, "%"), None),
        ("Crossflow velocity", fmt(result["recommended_crossflow_velocity_ms"], 2, " m/s"), None),
        ("Recovery rate", fmt(result["recommended_recovery_rate_pct"], 1, "%"), None),
        ("Cleaning frequency", fmt(result["recommended_cleaning_frequency_hr"], 0, " h"), None),
    ]
)
metric_row(
    [
        ("Predicted flux", fmt(result["predicted_flux_lmh"], 1, " LMH"), None),
        ("Predicted TMP", fmt(result["predicted_tmp_bar"], 2, " bar"), None),
        ("Predicted quality", fmt(result["predicted_permeate_contaminant_mg_l"], 2, " mg/L"), None),
        ("Predicted cost", fmt(result["predicted_operating_cost_gbp_hr"], 2, " GBP/h"), None),
    ]
)
metric_row(
    [
        ("Cost savings", fmt(result["estimated_cost_savings_pct"], 1, "%"), None),
        ("Energy savings", fmt(result["estimated_energy_savings_pct"], 1, "%"), None),
        ("Permeability", fmt(result["predicted_permeability_pct"], 1, "%"), None),
        ("Status", result["optimisation_status"], None),
    ]
)

st.success(result["recommended_action"])

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=["Pump speed", "Crossflow", "Recovery"],
        y=[
            current_pump_speed_pct if submitted else float(row["pump_speed_pct"]),
            current_crossflow_velocity_ms if submitted else float(row["crossflow_velocity_ms"]),
            current_recovery_rate_pct if submitted else float(row["recovery_rate_pct"]),
        ],
        name="Current",
    )
)
fig.add_trace(
    go.Bar(
        x=["Pump speed", "Crossflow", "Recovery"],
        y=[
            result["recommended_pump_speed_pct"],
            result["recommended_crossflow_velocity_ms"],
            result["recommended_recovery_rate_pct"],
        ],
        name="Recommended",
    )
)
fig.update_layout(
    title="Current vs Recommended Setpoints",
    barmode="group",
    height=420,
    template="plotly_white",
    yaxis_title="Value",
)
st.plotly_chart(fig, use_container_width=True)
