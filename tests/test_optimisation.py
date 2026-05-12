"""Tests for optimisation recommendation functions."""

import pytest

from src.optimisation import optimise_operating_conditions, recommend_operating_point


def test_recommend_operating_point_returns_expected_fields() -> None:
    """Optimisation placeholder should expose key recommendation fields."""
    recommendation = recommend_operating_point(
        target_recovery=0.75,
        max_pressure_bar=3.0,
    )

    assert recommendation["target_recovery"] == 0.75
    assert "recommended_pressure_bar" in recommendation
    assert "recommendation" in recommendation


def test_recommend_operating_point_validates_target_recovery() -> None:
    """Target recovery should be constrained to a fractional range."""
    with pytest.raises(ValueError):
        recommend_operating_point(target_recovery=1.2, max_pressure_bar=3.0)


def test_optimise_operating_conditions_returns_feasible_recommendation() -> None:
    """The constrained optimiser should return required setpoints and outcomes."""
    recommendation = optimise_operating_conditions(
        feed_flow_m3h=120.0,
        feed_temperature_c=20.0,
        feed_ph=7.2,
        feed_conductivity_us_cm=8_500.0,
        feed_turbidity_ntu=8.0,
        feed_suspended_solids_mg_l=65.0,
        feed_contaminant_mg_l=70.0,
        current_pump_speed_pct=62.0,
        current_crossflow_velocity_ms=1.7,
        current_recovery_rate_pct=70.0,
        current_fouling_index=0.18,
        current_transmembrane_pressure_bar=1.4,
        current_normalised_permeability_pct=82.0,
        minimum_flux_lmh=26.0,
        max_tmp_bar=3.0,
        minimum_permeability_pct=68.0,
        max_permeate_contaminant_mg_l=4.0,
    )

    assert recommendation["optimisation_status"] == "optimal"
    assert recommendation["predicted_flux_lmh"] >= 26.0 - 1e-6
    assert recommendation["predicted_tmp_bar"] <= 3.0 + 1e-6
    assert recommendation["predicted_permeability_pct"] >= 68.0 - 1e-6
    assert recommendation["predicted_permeate_contaminant_mg_l"] <= 4.0 + 1e-6
    assert 55.0 <= recommendation["recommended_recovery_rate_pct"] <= 82.0
