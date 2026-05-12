"""Tests for membrane simulation starter functions."""

import pytest

from src.membrane_simulation import estimate_flux, estimate_recovery


def test_estimate_flux_multiplies_permeability_and_pressure() -> None:
    """Flux placeholder should use the basic permeability-pressure relation."""
    assert estimate_flux(permeability=12.5, transmembrane_pressure=2.0) == 25.0


def test_estimate_recovery_rejects_non_positive_feed_flow() -> None:
    """Recovery calculation should guard against invalid feed flow."""
    with pytest.raises(ValueError):
        estimate_recovery(feed_flow=0.0, permeate_flow=1.0)
