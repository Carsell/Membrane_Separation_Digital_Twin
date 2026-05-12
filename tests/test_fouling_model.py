"""Tests for fouling model starter functions."""

import pytest

from src.fouling_model import update_permeability


def test_update_permeability_applies_fouling_and_recovery() -> None:
    """Placeholder permeability model should apply fouling then recovery."""
    result = update_permeability(
        initial_permeability=100.0,
        fouling_index=0.2,
        cleaning_recovery=0.5,
    )

    assert result == 90.0


def test_update_permeability_validates_fouling_index() -> None:
    """Fouling index should be constrained to a fractional range."""
    with pytest.raises(ValueError):
        update_permeability(initial_permeability=100.0, fouling_index=1.5)
