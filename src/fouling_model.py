"""Fouling and cleaning models for synthetic membrane operations.

The functions here encode simplified process-engineering assumptions:
particulate loading, high recovery, and weak crossflow accelerate fouling;
backwash removes mostly reversible fouling; CIP removes more fouling but can
fail or leave irreversible permeability loss behind.
"""

from __future__ import annotations

import numpy as np


def calculate_fouling_rate(
    turbidity_ntu: float,
    suspended_solids_mg_l: float,
    recovery_rate_pct: float,
    crossflow_velocity_ms: float,
    feed_temperature_c: float,
    anomaly_multiplier: float = 1.0,
) -> float:
    """Estimate hourly fouling-index growth from process conditions.

    Returns:
        Fractional increase in fouling index per operating hour.
    """
    if crossflow_velocity_ms <= 0:
        raise ValueError("crossflow_velocity_ms must be positive.")

    turbidity_factor = max(turbidity_ntu, 0) / 10
    solids_factor = max(suspended_solids_mg_l, 0) / 80
    recovery_factor = np.exp(max(recovery_rate_pct - 70, 0) / 22)
    crossflow_factor = np.clip(1.8 / crossflow_velocity_ms, 0.55, 2.4)
    temperature_factor = np.clip(1 + (feed_temperature_c - 20) * 0.012, 0.82, 1.25)

    # Base fouling is deliberately small because the state accumulates over
    # thousands of hourly observations.
    rate = (
        0.00068
        * (0.45 + 0.35 * turbidity_factor + 0.30 * solids_factor)
        * recovery_factor
        * crossflow_factor
        * temperature_factor
        * anomaly_multiplier
    )
    return float(np.clip(rate, 0.00005, 0.012))


def apply_backwash(fouling_index: float, effectiveness_pct: float) -> float:
    """Reduce reversible fouling after a backwash event."""
    if not 0 <= fouling_index <= 1:
        raise ValueError("fouling_index must be between 0 and 1.")
    if not 0 <= effectiveness_pct <= 100:
        raise ValueError("effectiveness_pct must be between 0 and 100.")

    removable_fraction = 0.28
    removed = fouling_index * removable_fraction * effectiveness_pct / 100
    return float(np.clip(fouling_index - removed, 0, 1))


def apply_cip(fouling_index: float, effectiveness_pct: float) -> float:
    """Reduce fouling after chemical cleaning in place."""
    if not 0 <= fouling_index <= 1:
        raise ValueError("fouling_index must be between 0 and 1.")
    if not 0 <= effectiveness_pct <= 100:
        raise ValueError("effectiveness_pct must be between 0 and 100.")

    removable_fraction = 0.82
    removed = fouling_index * removable_fraction * effectiveness_pct / 100
    residual_floor = 0.03
    return float(np.clip(max(fouling_index - removed, residual_floor), 0, 1))


def update_fouling_index(
    current_fouling_index: float,
    fouling_rate: float,
    backwash_event: bool = False,
    cip_event: bool = False,
    cleaning_effectiveness_pct: float = 0.0,
) -> float:
    """Advance fouling by one hour and apply any cleaning event."""
    if not 0 <= current_fouling_index <= 1:
        raise ValueError("current_fouling_index must be between 0 and 1.")
    if fouling_rate < 0:
        raise ValueError("fouling_rate must be non-negative.")

    fouling_index = float(np.clip(current_fouling_index + fouling_rate, 0, 1))
    if cip_event:
        fouling_index = apply_cip(fouling_index, cleaning_effectiveness_pct)
    elif backwash_event:
        fouling_index = apply_backwash(fouling_index, cleaning_effectiveness_pct)
    return fouling_index


def update_permeability(
    initial_permeability: float,
    fouling_index: float,
    cleaning_recovery: float = 0.0,
    irreversible_loss_fraction: float = 0.0,
) -> float:
    """Estimate effective permeability after fouling and cleaning recovery.

    Args:
        initial_permeability: Clean-water baseline permeability in L/m2/h/bar.
        fouling_index: Fractional fouling severity from 0 to 1.
        cleaning_recovery: Fraction of reversible permeability loss recovered.
        irreversible_loss_fraction: Long-term unrecoverable loss from ageing or
            repeated failed cleaning cycles.
    """
    if initial_permeability <= 0:
        raise ValueError("initial_permeability must be positive.")
    if not 0 <= fouling_index <= 1:
        raise ValueError("fouling_index must be between 0 and 1.")
    if not 0 <= cleaning_recovery <= 1:
        raise ValueError("cleaning_recovery must be between 0 and 1.")
    if not 0 <= irreversible_loss_fraction < 1:
        raise ValueError("irreversible_loss_fraction must be in [0, 1).")

    aged_baseline = initial_permeability * (1 - irreversible_loss_fraction)
    fouled = aged_baseline * (1 - fouling_index)
    recovered = fouled + (aged_baseline - fouled) * cleaning_recovery
    return float(max(recovered, 0.0))
