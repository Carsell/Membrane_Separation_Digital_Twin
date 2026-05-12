"""Physics-informed membrane process calculations.

The relationships in this module are intentionally transparent engineering
approximations for synthetic data generation. They are suitable for a portfolio
digital twin prototype, but they do not represent proprietary membrane designs,
plant data, or any specific commercial technology.
"""

from __future__ import annotations

import numpy as np


def temperature_correction(feed_temperature_c: float, reference_c: float = 20.0) -> float:
    """Estimate viscosity-driven permeability change relative to 20 C.

    Warmer water is less viscous and normally produces higher apparent
    permeability. A 2.5% per degree correction is a common simple approximation
    for early-stage synthetic membrane studies.
    """
    return float(1.025 ** (feed_temperature_c - reference_c))


def estimate_flux(
    permeability: float,
    transmembrane_pressure: float,
    osmotic_pressure_bar: float = 0.0,
    concentration_polarisation_factor: float = 0.0,
) -> float:
    """Estimate membrane flux in L/m2/h from permeability and net pressure.

    Args:
        permeability: Effective permeability in L/m2/h/bar.
        transmembrane_pressure: Applied transmembrane pressure in bar.
        osmotic_pressure_bar: Osmotic pressure penalty in bar.
        concentration_polarisation_factor: Fractional flux penalty from 0 to 1.

    Returns:
        Estimated membrane flux in L/m2/h.
    """
    if permeability < 0:
        raise ValueError("permeability must be non-negative.")
    if transmembrane_pressure < 0:
        raise ValueError("transmembrane_pressure must be non-negative.")
    if not 0 <= concentration_polarisation_factor < 1:
        raise ValueError("concentration_polarisation_factor must be in [0, 1).")

    net_pressure = max(transmembrane_pressure - osmotic_pressure_bar, 0.0)
    return permeability * net_pressure * (1 - concentration_polarisation_factor)


def estimate_recovery(feed_flow: float, permeate_flow: float) -> float:
    """Estimate process recovery as permeate flow divided by feed flow."""
    if feed_flow <= 0:
        raise ValueError("feed_flow must be positive.")
    if permeate_flow < 0:
        raise ValueError("permeate_flow must be non-negative.")
    return permeate_flow / feed_flow


def estimate_stream_flows(
    feed_flow_m3h: float,
    recovery_rate_pct: float,
) -> tuple[float, float]:
    """Calculate permeate and concentrate flows from feed flow and recovery."""
    if feed_flow_m3h <= 0:
        raise ValueError("feed_flow_m3h must be positive.")
    if not 0 < recovery_rate_pct < 100:
        raise ValueError("recovery_rate_pct must be between 0 and 100.")

    permeate_flow_m3h = feed_flow_m3h * recovery_rate_pct / 100
    concentrate_flow_m3h = feed_flow_m3h - permeate_flow_m3h
    return permeate_flow_m3h, concentrate_flow_m3h


def estimate_transmembrane_pressure(
    required_flux_lmh: float,
    permeability_lmh_bar: float,
    salinity_mg_l: float,
    fouling_index: float,
    feed_flow_m3h: float,
    suspended_solids_mg_l: float,
) -> float:
    """Estimate transmembrane pressure needed to sustain the target flux.

    The pressure estimate combines hydraulic demand with simple penalties for
    salinity, solids loading, feed flow, and fouling resistance.
    """
    if permeability_lmh_bar <= 0:
        raise ValueError("permeability_lmh_bar must be positive.")

    osmotic_penalty_bar = 0.08 + salinity_mg_l / 65_000
    fouling_resistance_bar = 0.9 * fouling_index
    solids_penalty_bar = 0.0025 * max(suspended_solids_mg_l - 25, 0)
    flow_penalty_bar = 0.003 * max(feed_flow_m3h - 120, 0)
    hydraulic_pressure_bar = required_flux_lmh / permeability_lmh_bar

    return float(
        np.clip(
            hydraulic_pressure_bar
            + osmotic_penalty_bar
            + fouling_resistance_bar
            + solids_penalty_bar
            + flow_penalty_bar,
            0.45,
            6.5,
        )
    )


def estimate_rejection_rate(
    base_rejection_pct: float,
    fouling_index: float,
    transmembrane_pressure_bar: float,
    feed_ph: float,
    anomaly_type: str = "normal",
) -> float:
    """Estimate contaminant rejection under operating and anomaly conditions."""
    ph_penalty = 1.4 * abs(feed_ph - 7.3)
    pressure_penalty = 0.9 * max(transmembrane_pressure_bar - 3.8, 0)

    # A light cake layer can improve apparent rejection, while severe fouling
    # and high pressure increase breakthrough risk.
    fouling_bonus = 1.2 * np.exp(-((fouling_index - 0.25) / 0.22) ** 2)
    severe_fouling_penalty = 3.0 * max(fouling_index - 0.65, 0)
    anomaly_penalty = {
        "feed_quality_shock": 1.2,
        "selectivity_loss": 8.0,
        "sensor_drift": 0.4,
        "pressure_spike": 1.5,
    }.get(anomaly_type, 0.0)

    rejection_pct = (
        base_rejection_pct
        + fouling_bonus
        - severe_fouling_penalty
        - ph_penalty
        - pressure_penalty
        - anomaly_penalty
    )
    return float(np.clip(rejection_pct, 65.0, 99.7))


def estimate_selectivity_index(
    lithium_recovery_pct: float,
    contaminant_rejection_pct: float,
    anomaly_type: str = "normal",
) -> float:
    """Estimate a synthetic selectivity index for resource recovery."""
    contaminant_passage = max(100 - contaminant_rejection_pct, 0.5)
    selectivity = (lithium_recovery_pct / contaminant_passage) * 1.8
    if anomaly_type == "selectivity_loss":
        selectivity *= 0.45
    return float(np.clip(selectivity, 1.0, 60.0))


def estimate_specific_energy(
    transmembrane_pressure_bar: float,
    pump_speed_pct: float,
    fouling_index: float,
    salinity_mg_l: float,
) -> float:
    """Estimate specific energy consumption in kWh per m3 of permeate."""
    pressure_load = 0.18 * transmembrane_pressure_bar
    pump_load = 0.0065 * pump_speed_pct
    fouling_load = 0.35 * fouling_index
    osmotic_load = salinity_mg_l / 120_000
    return float(np.clip(0.18 + pressure_load + pump_load + fouling_load + osmotic_load, 0.25, 3.2))
