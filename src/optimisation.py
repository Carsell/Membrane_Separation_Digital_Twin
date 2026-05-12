"""Process optimisation recommendations for membrane operations.

The optimisation layer acts as digital twin decision support: it searches for
lower-cost operating conditions while protecting productivity, membrane health
and permeate quality. The calculations are transparent engineering surrogates
for portfolio use, not proprietary plant-control logic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from src.fouling_model import calculate_fouling_rate
from src.membrane_simulation import (
    estimate_rejection_rate,
    estimate_specific_energy,
    estimate_transmembrane_pressure,
)


@dataclass(frozen=True)
class OptimisationConfig:
    """Configuration values for the membrane optimisation surrogate."""

    membrane_area_m2: float = 2_500.0
    baseline_permeability_lmh_bar: float = 52.0
    energy_price_gbp_kwh: float = 0.22
    chemical_price_gbp_kg: float = 1.35
    cleaning_event_cost_gbp: float = 260.0
    base_rejection_pct: float = 96.8
    min_pump_speed_pct: float = 35.0
    max_pump_speed_pct: float = 100.0
    min_crossflow_velocity_ms: float = 0.75
    max_crossflow_velocity_ms: float = 2.65
    min_recovery_rate_pct: float = 55.0
    max_recovery_rate_pct: float = 82.0
    min_cleaning_frequency_hr: float = 24.0
    max_cleaning_frequency_hr: float = 720.0


def _validate_inputs(
    feed_flow_m3h: float,
    feed_temperature_c: float,
    feed_ph: float,
    feed_conductivity_us_cm: float,
    feed_turbidity_ntu: float,
    feed_suspended_solids_mg_l: float,
    feed_contaminant_mg_l: float,
    current_pump_speed_pct: float,
    current_crossflow_velocity_ms: float,
    current_recovery_rate_pct: float,
    current_fouling_index: float,
    current_transmembrane_pressure_bar: float,
    current_normalised_permeability_pct: float,
) -> None:
    """Validate optimisation inputs before numerical search."""
    positive_values = {
        "feed_flow_m3h": feed_flow_m3h,
        "feed_conductivity_us_cm": feed_conductivity_us_cm,
        "feed_turbidity_ntu": feed_turbidity_ntu,
        "feed_suspended_solids_mg_l": feed_suspended_solids_mg_l,
        "feed_contaminant_mg_l": feed_contaminant_mg_l,
        "current_crossflow_velocity_ms": current_crossflow_velocity_ms,
        "current_transmembrane_pressure_bar": current_transmembrane_pressure_bar,
        "current_normalised_permeability_pct": current_normalised_permeability_pct,
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    if not 0 <= current_fouling_index <= 1:
        raise ValueError("current_fouling_index must be between 0 and 1.")
    if not 0 < current_pump_speed_pct <= 100:
        raise ValueError("current_pump_speed_pct must be between 0 and 100.")
    if not 0 < current_recovery_rate_pct < 100:
        raise ValueError("current_recovery_rate_pct must be between 0 and 100.")
    if not 0 <= feed_temperature_c <= 45:
        raise ValueError("feed_temperature_c is outside the supported range.")
    if not 0 < feed_ph < 14:
        raise ValueError("feed_ph must be between 0 and 14.")


def _predict_operating_outcomes(
    decision_variables: np.ndarray,
    *,
    feed_flow_m3h: float,
    feed_temperature_c: float,
    feed_ph: float,
    feed_conductivity_us_cm: float,
    feed_turbidity_ntu: float,
    feed_suspended_solids_mg_l: float,
    feed_contaminant_mg_l: float,
    current_fouling_index: float,
    current_transmembrane_pressure_bar: float,
    current_normalised_permeability_pct: float,
    config: OptimisationConfig,
) -> dict[str, float]:
    """Predict process outcomes for one candidate operating point.

    The surrogate reflects process-engineering logic:
    - higher recovery and lower crossflow increase fouling risk;
    - shorter cleaning frequency reduces average fouling but adds cleaning cost;
    - permeability decline drives up TMP and energy demand;
    - pressure, pH and fouling influence contaminant breakthrough.
    """
    pump_speed_pct, crossflow_velocity_ms, recovery_rate_pct, cleaning_frequency_hr = decision_variables

    salinity_mg_l = feed_conductivity_us_cm * 0.61
    fouling_rate = calculate_fouling_rate(
        turbidity_ntu=feed_turbidity_ntu,
        suspended_solids_mg_l=feed_suspended_solids_mg_l,
        recovery_rate_pct=recovery_rate_pct,
        crossflow_velocity_ms=crossflow_velocity_ms,
        feed_temperature_c=feed_temperature_c,
    )

    average_fouling_growth = fouling_rate * cleaning_frequency_hr * 0.55
    cleaning_control = 0.075 * np.sqrt(config.min_cleaning_frequency_hr / cleaning_frequency_hr)
    predicted_fouling_index = np.clip(
        current_fouling_index + average_fouling_growth - cleaning_control,
        0.02,
        0.95,
    )

    fouling_delta = predicted_fouling_index - current_fouling_index
    crossflow_relief = 4.0 * max(crossflow_velocity_ms - 1.65, 0)
    predicted_permeability_pct = np.clip(
        current_normalised_permeability_pct - 44.0 * max(fouling_delta, 0) + crossflow_relief,
        25.0,
        118.0,
    )
    predicted_permeability_lmh_bar = (
        config.baseline_permeability_lmh_bar * predicted_permeability_pct / 100
    )

    target_flux_lmh = feed_flow_m3h * (recovery_rate_pct / 100) * 1_000 / config.membrane_area_m2
    hydraulic_tmp_bar = estimate_transmembrane_pressure(
        required_flux_lmh=target_flux_lmh,
        permeability_lmh_bar=max(predicted_permeability_lmh_bar, 1.0),
        salinity_mg_l=salinity_mg_l,
        fouling_index=predicted_fouling_index,
        feed_flow_m3h=feed_flow_m3h,
        suspended_solids_mg_l=feed_suspended_solids_mg_l,
    )

    pump_pressure_factor = 0.82 + 0.0033 * pump_speed_pct
    crossflow_pressure_relief = 0.12 * max(crossflow_velocity_ms - 1.7, 0)
    predicted_tmp_bar = np.clip(
        0.68 * hydraulic_tmp_bar
        + 0.32 * current_transmembrane_pressure_bar
        + 0.35 * max(recovery_rate_pct - 72.0, 0) / 10
        + 0.45 * max(1.35 - crossflow_velocity_ms, 0)
        + 0.18 * predicted_fouling_index
        - crossflow_pressure_relief,
        0.45,
        7.5,
    )

    achievable_flux_lmh = predicted_permeability_lmh_bar * predicted_tmp_bar * 0.92
    pump_capacity_lmh = target_flux_lmh * pump_pressure_factor
    predicted_flux_lmh = float(np.clip(min(target_flux_lmh, achievable_flux_lmh, pump_capacity_lmh), 0, 85))

    rejection_rate_pct = estimate_rejection_rate(
        base_rejection_pct=config.base_rejection_pct,
        fouling_index=float(predicted_fouling_index),
        transmembrane_pressure_bar=float(predicted_tmp_bar),
        feed_ph=feed_ph,
    )
    predicted_permeate_contaminant_mg_l = feed_contaminant_mg_l * (1 - rejection_rate_pct / 100)

    specific_energy_kwh_m3 = estimate_specific_energy(
        transmembrane_pressure_bar=float(predicted_tmp_bar),
        pump_speed_pct=float(pump_speed_pct),
        fouling_index=float(predicted_fouling_index),
        salinity_mg_l=salinity_mg_l,
    )
    # Crossflow helps limit fouling but requires recirculation energy, so the
    # optimiser must trade membrane protection against pumping cost.
    specific_energy_kwh_m3 += 0.045 * crossflow_velocity_ms**2
    permeate_flow_m3h = feed_flow_m3h * recovery_rate_pct / 100
    energy_consumption_kwh = specific_energy_kwh_m3 * permeate_flow_m3h
    energy_cost_gbp_hr = energy_consumption_kwh * config.energy_price_gbp_kwh

    chemical_dose_mg_l = 4.5 + 0.0015 * salinity_mg_l + 0.04 * feed_suspended_solids_mg_l
    chemical_cost_gbp_hr = chemical_dose_mg_l * feed_flow_m3h / 1_000 * config.chemical_price_gbp_kg
    cleaning_cost_gbp_hr = config.cleaning_event_cost_gbp / cleaning_frequency_hr
    predicted_operating_cost_gbp_hr = energy_cost_gbp_hr + chemical_cost_gbp_hr + cleaning_cost_gbp_hr

    return {
        "predicted_flux_lmh": float(predicted_flux_lmh),
        "predicted_tmp_bar": float(predicted_tmp_bar),
        "predicted_permeability_pct": float(predicted_permeability_pct),
        "predicted_permeate_contaminant_mg_l": float(predicted_permeate_contaminant_mg_l),
        "predicted_operating_cost_gbp_hr": float(predicted_operating_cost_gbp_hr),
        "predicted_specific_energy_kwh_m3": float(specific_energy_kwh_m3),
        "predicted_fouling_index": float(predicted_fouling_index),
    }


def _recommended_action(
    outcomes: dict[str, float],
    *,
    minimum_flux_lmh: float,
    max_tmp_bar: float,
    minimum_permeability_pct: float,
    max_permeate_contaminant_mg_l: float,
    cleaning_frequency_hr: float,
) -> str:
    """Translate optimisation outcomes into operator-facing guidance."""
    tolerance = 1e-6
    if outcomes["predicted_permeate_contaminant_mg_l"] > max_permeate_contaminant_mg_l + tolerance:
        return "Hold production target and prioritise permeate quality investigation."
    if outcomes["predicted_tmp_bar"] > max_tmp_bar + tolerance:
        return "Reduce pressure stress and increase crossflow before raising recovery."
    if outcomes["predicted_permeability_pct"] < minimum_permeability_pct - tolerance:
        return "Schedule cleaning and operate at conservative recovery until permeability recovers."
    if outcomes["predicted_flux_lmh"] < minimum_flux_lmh - tolerance:
        return "Increase pump speed or recovery only after checking fouling and quality constraints."
    if cleaning_frequency_hr <= 72:
        return "Operate with intensified cleaning frequency to control fouling risk."
    return "Adopt recommended setpoints and monitor TMP, flux and permeate quality."


def optimise_operating_conditions(
    *,
    feed_flow_m3h: float,
    feed_temperature_c: float,
    feed_ph: float,
    feed_conductivity_us_cm: float,
    feed_turbidity_ntu: float,
    feed_suspended_solids_mg_l: float,
    feed_contaminant_mg_l: float,
    current_pump_speed_pct: float,
    current_crossflow_velocity_ms: float,
    current_recovery_rate_pct: float,
    current_fouling_index: float,
    current_transmembrane_pressure_bar: float,
    current_normalised_permeability_pct: float,
    minimum_flux_lmh: float = 28.0,
    max_tmp_bar: float = 3.0,
    minimum_permeability_pct: float = 70.0,
    max_permeate_contaminant_mg_l: float = 3.8,
    config: OptimisationConfig | None = None,
) -> dict[str, float | str]:
    """Recommend cost-minimising membrane operating conditions.

    Args:
        feed_*: Current feed stream measurements.
        current_*: Current membrane operating state.
        minimum_flux_lmh: Lower productivity constraint.
        max_tmp_bar: Upper transmembrane-pressure constraint.
        minimum_permeability_pct: Lower membrane-health constraint.
        max_permeate_contaminant_mg_l: Upper permeate quality constraint.
        config: Optional optimisation configuration.

    Returns:
        Dictionary of recommended setpoints, predicted outcomes, savings, action
        text and optimisation status.
    """
    cfg = config or OptimisationConfig()
    _validate_inputs(
        feed_flow_m3h,
        feed_temperature_c,
        feed_ph,
        feed_conductivity_us_cm,
        feed_turbidity_ntu,
        feed_suspended_solids_mg_l,
        feed_contaminant_mg_l,
        current_pump_speed_pct,
        current_crossflow_velocity_ms,
        current_recovery_rate_pct,
        current_fouling_index,
        current_transmembrane_pressure_bar,
        current_normalised_permeability_pct,
    )

    if minimum_flux_lmh <= 0:
        raise ValueError("minimum_flux_lmh must be positive.")
    if max_tmp_bar <= 0:
        raise ValueError("max_tmp_bar must be positive.")
    if minimum_permeability_pct <= 0:
        raise ValueError("minimum_permeability_pct must be positive.")
    if max_permeate_contaminant_mg_l <= 0:
        raise ValueError("max_permeate_contaminant_mg_l must be positive.")

    bounds = [
        (cfg.min_pump_speed_pct, cfg.max_pump_speed_pct),
        (cfg.min_crossflow_velocity_ms, cfg.max_crossflow_velocity_ms),
        (cfg.min_recovery_rate_pct, cfg.max_recovery_rate_pct),
        (cfg.min_cleaning_frequency_hr, cfg.max_cleaning_frequency_hr),
    ]

    current_decision = np.array(
        [
            np.clip(current_pump_speed_pct, *bounds[0]),
            np.clip(current_crossflow_velocity_ms, *bounds[1]),
            np.clip(current_recovery_rate_pct, *bounds[2]),
            168.0,
        ],
        dtype=float,
    )

    def predict(x: np.ndarray) -> dict[str, float]:
        return _predict_operating_outcomes(
            x,
            feed_flow_m3h=feed_flow_m3h,
            feed_temperature_c=feed_temperature_c,
            feed_ph=feed_ph,
            feed_conductivity_us_cm=feed_conductivity_us_cm,
            feed_turbidity_ntu=feed_turbidity_ntu,
            feed_suspended_solids_mg_l=feed_suspended_solids_mg_l,
            feed_contaminant_mg_l=feed_contaminant_mg_l,
            current_fouling_index=current_fouling_index,
            current_transmembrane_pressure_bar=current_transmembrane_pressure_bar,
            current_normalised_permeability_pct=current_normalised_permeability_pct,
            config=cfg,
        )

    # The objective is hourly operating cost. Constraints below enforce the
    # digital twin guardrails for productivity, TMP, permeability and quality.
    def objective(x: np.ndarray) -> float:
        outcomes = predict(x)
        return outcomes["predicted_operating_cost_gbp_hr"]

    constraints = [
        {"type": "ineq", "fun": lambda x: predict(x)["predicted_flux_lmh"] - minimum_flux_lmh},
        {"type": "ineq", "fun": lambda x: max_tmp_bar - predict(x)["predicted_tmp_bar"]},
        {
            "type": "ineq",
            "fun": lambda x: predict(x)["predicted_permeability_pct"] - minimum_permeability_pct,
        },
        {
            "type": "ineq",
            "fun": lambda x: max_permeate_contaminant_mg_l
            - predict(x)["predicted_permeate_contaminant_mg_l"],
        },
    ]

    result = minimize(
        objective,
        current_decision,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-7, "disp": False},
    )

    if result.success:
        recommended = result.x
        status = "optimal"
    else:
        # If the strict problem is infeasible, return the best bounded point from
        # SciPy so the dashboard can still show a defensible advisory result.
        recommended = np.clip(result.x, [b[0] for b in bounds], [b[1] for b in bounds])
        status = f"suboptimal: {result.message}"

    outcomes = predict(recommended)
    current_outcomes = predict(current_decision)

    cost_savings_pct = (
        (current_outcomes["predicted_operating_cost_gbp_hr"] - outcomes["predicted_operating_cost_gbp_hr"])
        / current_outcomes["predicted_operating_cost_gbp_hr"]
        * 100
    )
    energy_savings_pct = (
        (current_outcomes["predicted_specific_energy_kwh_m3"] - outcomes["predicted_specific_energy_kwh_m3"])
        / current_outcomes["predicted_specific_energy_kwh_m3"]
        * 100
    )

    action = _recommended_action(
        outcomes,
        minimum_flux_lmh=minimum_flux_lmh,
        max_tmp_bar=max_tmp_bar,
        minimum_permeability_pct=minimum_permeability_pct,
        max_permeate_contaminant_mg_l=max_permeate_contaminant_mg_l,
        cleaning_frequency_hr=float(recommended[3]),
    )

    return {
        "recommended_pump_speed_pct": float(recommended[0]),
        "recommended_crossflow_velocity_ms": float(recommended[1]),
        "recommended_recovery_rate_pct": float(recommended[2]),
        "recommended_cleaning_frequency_hr": float(recommended[3]),
        "predicted_flux_lmh": outcomes["predicted_flux_lmh"],
        "predicted_tmp_bar": outcomes["predicted_tmp_bar"],
        "predicted_permeability_pct": outcomes["predicted_permeability_pct"],
        "predicted_permeate_contaminant_mg_l": outcomes["predicted_permeate_contaminant_mg_l"],
        "predicted_operating_cost_gbp_hr": outcomes["predicted_operating_cost_gbp_hr"],
        "estimated_cost_savings_pct": float(cost_savings_pct),
        "estimated_energy_savings_pct": float(energy_savings_pct),
        "recommended_action": action,
        "optimisation_status": status,
    }


def optimize_operating_conditions(**kwargs: float) -> dict[str, float | str]:
    """US spelling alias for ``optimise_operating_conditions``."""
    return optimise_operating_conditions(**kwargs)


def recommend_operating_point(
    target_recovery: float,
    max_pressure_bar: float,
) -> dict[str, float | str]:
    """Return a backward-compatible starter recommendation.

    This wrapper preserves the original public function used by the starter
    tests. New digital twin code should call ``optimise_operating_conditions``.
    """
    if not 0 < target_recovery < 1:
        raise ValueError("target_recovery must be between 0 and 1.")
    if max_pressure_bar <= 0:
        raise ValueError("max_pressure_bar must be positive.")

    recovery_pct = target_recovery * 100
    return {
        "recommended_pressure_bar": min(max_pressure_bar, 2.0),
        "recommended_recovery_rate_pct": recovery_pct,
        "target_recovery": target_recovery,
        "recommendation": "Use optimise_operating_conditions for full constrained decision support.",
    }
