"""Tests for physics-informed synthetic data generation."""

from src.data_generator import generate_synthetic_dataset


def test_generate_synthetic_dataset_returns_full_year_schema() -> None:
    """The generator should expose the requested membrane digital twin schema."""
    data = generate_synthetic_dataset()

    assert len(data) == 365 * 24
    assert "membrane_flux_lmh" in data.columns
    assert "transmembrane_pressure_bar" in data.columns
    assert "fouling_index" in data.columns
    assert "system_health_score" in data.columns
    assert "anomaly_flag" in data.columns
    assert {
        "normal",
        "feed_quality_shock",
        "rapid_fouling",
        "pressure_spike",
        "permeability_decline",
        "cleaning_failure",
        "sensor_drift",
        "pump_instability",
        "selectivity_loss",
    }.issubset(set(data["anomaly_type"]))
