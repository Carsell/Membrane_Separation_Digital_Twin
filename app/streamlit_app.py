"""Streamlit home page for the Membrane Separation Digital Twin dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard_utils import (
    PLOTLY_TEMPLATE,
    configure_page,
    filter_data_sidebar,
    fmt,
    latest_row,
    load_dashboard_data,
    metric_row,
    page_header,
    status_banner,
)


def main() -> None:
    """Render the dashboard landing page."""
    configure_page("Membrane Separation Digital Twin")
    data = load_dashboard_data()
    filtered = filter_data_sidebar(data)
    row = latest_row(filtered)

    page_header(
        "Membrane Separation Digital Twin",
        "Synthetic, physics-informed membrane operations dashboard for productivity, fouling, quality and cost decisions.",
    )
    st.info(
        "Portfolio note: this prototype uses synthetic process data inspired by membrane separation engineering. "
        "It does not use proprietary Evove data or represent any exact commercial technology."
    )
    status_banner(row)

    metric_row(
        [
            ("Flux", fmt(row["membrane_flux_lmh"], 1, " LMH"), None),
            ("TMP", fmt(row["transmembrane_pressure_bar"], 2, " bar"), None),
            ("Normalised permeability", fmt(row["normalised_permeability_pct"], 1, "%"), None),
            ("System health", fmt(row["system_health_score"], 1, "/100"), None),
        ]
    )

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        fig = px.line(
            filtered,
            x="timestamp",
            y=["membrane_flux_lmh", "normalised_permeability_pct", "system_health_score"],
            template=PLOTLY_TEMPLATE,
            title="Membrane Productivity and Health",
        )
        fig.update_layout(height=420, xaxis_title="Time", yaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        anomaly_counts = filtered["anomaly_type"].value_counts().reset_index()
        anomaly_counts.columns = ["Anomaly type", "Hours"]
        fig = px.bar(
            anomaly_counts,
            x="Hours",
            y="Anomaly type",
            orientation="h",
            template=PLOTLY_TEMPLATE,
            title="Operating State Mix",
            color="Anomaly type",
        )
        fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("What the dashboard is showing", expanded=False):
        st.write(
            "The digital twin combines operating measurements, synthetic labels and model outputs to explain "
            "how membrane productivity, pressure, fouling, separation quality and cost move together over time."
        )


if __name__ == "__main__":
    main()
