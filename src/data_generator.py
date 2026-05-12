"""Physics-informed synthetic data generation for membrane operations.

The generator creates hourly operating data for a non-proprietary membrane
separation digital twin prototype. It is inspired by public process-engineering
principles used across water treatment, desalination, and resource recovery,
but it does not represent proprietary Evove data or any specific commercial
membrane technology.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DATA_RAW_DIR
from src.fouling_model import calculate_fouling_rate, update_fouling_index, update_permeability
from src.membrane_simulation import (
    estimate_rejection_rate,
    estimate_selectivity_index,
    estimate_specific_energy,
    estimate_stream_flows,
    estimate_transmembrane_pressure,
    temperature_correction,
)


RAW_DATA_FILENAME = "synthetic_membrane_process_data.csv"


@dataclass(frozen=True)
class MembraneProcessConfig:
    """Configuration values for the synthetic membrane process."""

    membrane_area_m2: float = 2_500.0
    baseline_permeability_lmh_bar: float = 52.0
    base_feed_flow_m3h: float = 128.0
    energy_price_gbp_kwh: float = 0.22
    chemical_price_gbp_kg: float = 1.35
    cip_fixed_cost_gbp: float = 260.0
    backwash_fixed_cost_gbp: float = 18.0
    base_rejection_pct: float = 96.8


def _make_anomaly_schedule(n_hours: int, rng: np.random.Generator) -> np.ndarray:
    """Create a sparse anomaly schedule with named event windows."""
    anomaly_schedule = np.full(n_hours, "normal", dtype=object)
    event_specs = {
        "feed_quality_shock": (9, 8, 24),
        "rapid_fouling": (6, 10, 30),
        "pressure_spike": (8, 2, 8),
        "permeability_decline": (4, 18, 48),
        "sensor_drift": (4, 36, 96),
        "pump_instability": (7, 5, 18),
        "selectivity_loss": (5, 10, 36),
        "cleaning_failure": (2, 4, 8),
    }

    for anomaly_type, (count, min_duration, max_duration) in event_specs.items():
        for _ in range(count):
            start = int(rng.integers(24, max(n_hours - max_duration - 24, 25)))
            duration = int(rng.integers(min_duration, max_duration + 1))
            end = min(start + duration, n_hours)

            # Preserve existing non-normal labels so rare overlapping events do
            # not erase more severe operating abnormalities.
            window = anomaly_schedule[start:end]
            window[window == "normal"] = anomaly_type
            anomaly_schedule[start:end] = window

    return anomaly_schedule


def _quality_shock_multiplier(anomaly_type: str, rng: np.random.Generator) -> float:
    """Return a multiplier for feed-quality excursions."""
    if anomaly_type == "feed_quality_shock":
        return float(rng.uniform(2.0, 4.5))
    return 1.0


def _performance_state(system_health_score: float) -> str:
    """Map health score onto a readable operating state."""
    if system_health_score >= 85:
        return "healthy"
    if system_health_score >= 70:
        return "watch"
    if system_health_score >= 50:
        return "degraded"
    return "critical"


def _recommended_action(
    anomaly_type: str,
    cip_required: bool,
    permeate_quality_pass: bool,
    system_health_score: float,
) -> str:
    """Create concise operator-style recommendations."""
    if anomaly_type == "feed_quality_shock":
        return "Verify feed pretreatment and reduce recovery until feed quality stabilises."
    if anomaly_type == "rapid_fouling":
        return "Increase backwash frequency and inspect pretreatment solids removal."
    if anomaly_type == "pressure_spike":
        return "Check valves, pressure sensors and pump control loop."
    if anomaly_type == "permeability_decline":
        return "Plan CIP and review long-term permeability trend."
    if anomaly_type == "cleaning_failure":
        return "Investigate CIP chemistry, contact time and membrane integrity."
    if anomaly_type == "sensor_drift":
        return "Calibrate affected sensors and compare against lab measurements."
    if anomaly_type == "pump_instability":
        return "Inspect pump speed control and verify flow stability."
    if anomaly_type == "selectivity_loss":
        return "Reduce pressure and check membrane selectivity performance."
    if cip_required:
        return "Schedule CIP at the next operating window."
    if not permeate_quality_pass:
        return "Divert permeate and investigate quality breakthrough."
    if system_health_score < 70:
        return "Optimise pressure, crossflow and recovery to restore performance."
    return "Continue normal operation."


def _calculate_health_score(
    transmembrane_pressure_bar: float,
    normalised_permeability_pct: float,
    fouling_index: float,
    specific_energy_kwh_m3: float,
    permeate_quality_pass: bool,
    anomaly_type: str,
) -> float:
    """Calculate a digital-twin health score from process stress indicators."""
    tmp_penalty = max(transmembrane_pressure_bar - 2.8, 0) * 8.5
    permeability_penalty = max(92 - normalised_permeability_pct, 0) * 0.55
    fouling_penalty = fouling_index * 32
    energy_penalty = max(specific_energy_kwh_m3 - 1.15, 0) * 14
    quality_penalty = 18 if not permeate_quality_pass else 0
    anomaly_penalty = 8 if anomaly_type != "normal" else 0

    score = (
        100
        - tmp_penalty
        - permeability_penalty
        - fouling_penalty
        - energy_penalty
        - quality_penalty
        - anomaly_penalty
    )
    return float(np.clip(score, 0, 100))


def generate_synthetic_dataset(
    n_samples: int | None = None,
    seed: int = 42,
    start_timestamp: str = "2025-01-01 00:00:00",
    save_csv: bool = True,
) -> pd.DataFrame:
    """Generate physics-informed hourly membrane process data.

    Args:
        n_samples: Number of hourly observations. Defaults to 365 days.
        seed: Random seed for reproducible synthetic data.
        start_timestamp: Timestamp for the first synthetic observation.
        save_csv: Whether to save the generated data to ``data/raw``.

    Returns:
        DataFrame containing synthetic hourly process data.
    """
    config = MembraneProcessConfig()
    rng = np.random.default_rng(seed)
    n_hours = 365 * 24 if n_samples is None else n_samples
    if n_hours <= 0:
        raise ValueError("n_samples must be positive when provided.")

    timestamps = pd.date_range(start=start_timestamp, periods=n_hours, freq="h")
    anomaly_schedule = _make_anomaly_schedule(n_hours, rng)

    rows: list[dict[str, float | int | bool | str | pd.Timestamp]] = []
    fouling_index = 0.08
    irreversible_loss_fraction = 0.0
    hours_since_last_clean = 0
    hours_since_last_cip = 0
    hours_since_last_backwash = 0
    last_cleaning_effectiveness_pct = 0.0

    for i, timestamp in enumerate(timestamps):
        hour = int(timestamp.hour)
        operating_day = i // 24 + 1
        month = int(timestamp.month)
        day_of_week = int(timestamp.dayofweek)
        anomaly_type = str(anomaly_schedule[i])

        seasonal = np.sin(2 * np.pi * (operating_day - 90) / 365)
        daily = np.sin(2 * np.pi * (hour - 7) / 24)
        weekend_factor = 0.92 if day_of_week >= 5 else 1.0
        night_factor = 0.90 if hour < 5 else 1.0
        operating_schedule = weekend_factor * night_factor

        feed_flow_m3h = (
            config.base_feed_flow_m3h
            * operating_schedule
            * (1 + 0.08 * daily + 0.035 * seasonal)
            + rng.normal(0, 3.5)
        )
        if anomaly_type == "pump_instability":
            feed_flow_m3h += rng.normal(0, 12)
        feed_flow_m3h = float(np.clip(feed_flow_m3h, 82, 174))

        feed_temperature_c = float(
            np.clip(18.5 + 5.7 * seasonal + 0.9 * daily + rng.normal(0, 0.6), 7, 31)
        )

        # Conductivity and salinity are correlated but not identical; this
        # mirrors field measurements where ion composition shifts over time.
        shock_multiplier = _quality_shock_multiplier(anomaly_type, rng)
        feed_conductivity_us_cm = (
            8_600
            + 1_100 * seasonal
            + 260 * daily
            + rng.normal(0, 260)
        ) * (1 + 0.18 * (shock_multiplier - 1))
        feed_salinity_mg_l = feed_conductivity_us_cm * rng.normal(0.61, 0.025)

        feed_turbidity_ntu = rng.lognormal(mean=np.log(6.5), sigma=0.28) * shock_multiplier
        feed_suspended_solids_mg_l = (
            7.5 * feed_turbidity_ntu
            + rng.normal(8, 5)
            + 9 * max(shock_multiplier - 1, 0)
        )
        feed_contaminant_mg_l = (
            72
            + 7.5 * seasonal
            + 0.045 * feed_suspended_solids_mg_l
            + rng.normal(0, 4)
        ) * (1 + 0.28 * (shock_multiplier - 1))
        feed_lithium_mg_l = (
            24
            + 2.2 * np.cos(2 * np.pi * operating_day / 60)
            + 0.0015 * feed_salinity_mg_l
            + rng.normal(0, 1.3)
        )

        ph_drift = 0.0
        if anomaly_type == "sensor_drift":
            ph_drift = 0.003 * min(i % 72, 72) + rng.normal(0, 0.03)
        if anomaly_type == "feed_quality_shock":
            ph_drift += rng.normal(0.25, 0.18)
        feed_ph = float(np.clip(7.28 + 0.08 * seasonal + rng.normal(0, 0.08) + ph_drift, 6.15, 8.95))

        feed_turbidity_ntu = float(np.clip(feed_turbidity_ntu, 1.0, 95.0))
        feed_suspended_solids_mg_l = float(np.clip(feed_suspended_solids_mg_l, 8.0, 580.0))
        feed_contaminant_mg_l = float(np.clip(feed_contaminant_mg_l, 25.0, 380.0))
        feed_lithium_mg_l = float(np.clip(feed_lithium_mg_l, 4.0, 85.0))
        feed_salinity_mg_l = float(np.clip(feed_salinity_mg_l, 2_500.0, 18_000.0))
        feed_conductivity_us_cm = float(np.clip(feed_conductivity_us_cm, 4_000.0, 29_000.0))

        backwash_frequency_hr = 12 if feed_turbidity_ntu > 18 or feed_suspended_solids_mg_l > 150 else 24
        backwash_event = hours_since_last_backwash >= backwash_frequency_hr

        recovery_rate_pct = (
            72.0
            + 2.6 * seasonal
            - 5.2 * fouling_index
            - 0.022 * max(feed_suspended_solids_mg_l - 80, 0)
            + rng.normal(0, 0.9)
        )
        recovery_rate_pct = float(np.clip(recovery_rate_pct, 55.0, 82.0))

        crossflow_velocity_ms = (
            1.85
            + 0.0027 * (feed_flow_m3h - config.base_feed_flow_m3h)
            - 0.35 * fouling_index
            + rng.normal(0, 0.06)
        )
        if anomaly_type == "pump_instability":
            crossflow_velocity_ms += rng.normal(0, 0.25)
        crossflow_velocity_ms = float(np.clip(crossflow_velocity_ms, 0.75, 2.65))

        anomaly_multiplier = 2.9 if anomaly_type == "rapid_fouling" else 1.0
        if anomaly_type == "permeability_decline":
            anomaly_multiplier = 1.45
        fouling_rate = calculate_fouling_rate(
            turbidity_ntu=feed_turbidity_ntu,
            suspended_solids_mg_l=feed_suspended_solids_mg_l,
            recovery_rate_pct=recovery_rate_pct,
            crossflow_velocity_ms=crossflow_velocity_ms,
            feed_temperature_c=feed_temperature_c,
            anomaly_multiplier=anomaly_multiplier,
        )

        cip_required = (
            fouling_index > 0.76
            or hours_since_last_cip > 720
            or (fouling_index > 0.62 and feed_turbidity_ntu > 22)
            or anomaly_type == "cleaning_failure"
        )
        cip_event = bool(
            cip_required
            and (hour in {1, 2, 3, 4} or fouling_index > 0.84 or anomaly_type == "cleaning_failure")
        )

        cleaning_effectiveness_pct = 0.0
        cleaning_chemical_dose_mg_l = 0.0
        if cip_event:
            cleaning_failed = rng.random() < 0.13 or anomaly_type == "cleaning_failure"
            cleaning_effectiveness_pct = float(rng.uniform(24, 45) if cleaning_failed else rng.uniform(68, 92))
            cleaning_chemical_dose_mg_l = float(rng.uniform(120, 260))
            if cleaning_failed:
                anomaly_type = "cleaning_failure"
                irreversible_loss_fraction += float(rng.uniform(0.002, 0.007))
            else:
                irreversible_loss_fraction += float(rng.uniform(0.0005, 0.0025))
            hours_since_last_clean = 0
            hours_since_last_cip = 0
            hours_since_last_backwash = 0
            last_cleaning_effectiveness_pct = cleaning_effectiveness_pct
        elif backwash_event:
            cleaning_effectiveness_pct = float(rng.uniform(12, 28))
            cleaning_chemical_dose_mg_l = float(rng.uniform(4, 16))
            hours_since_last_clean = 0
            hours_since_last_backwash = 0
            last_cleaning_effectiveness_pct = cleaning_effectiveness_pct
        else:
            hours_since_last_clean += 1
            hours_since_last_backwash += 1
        if not cip_event:
            hours_since_last_cip += 1

        fouling_index = update_fouling_index(
            current_fouling_index=fouling_index,
            fouling_rate=fouling_rate,
            backwash_event=backwash_event,
            cip_event=cip_event,
            cleaning_effectiveness_pct=cleaning_effectiveness_pct,
        )
        irreversible_loss_fraction = float(np.clip(irreversible_loss_fraction + 0.000003, 0, 0.18))
        if anomaly_type == "permeability_decline":
            irreversible_loss_fraction = float(np.clip(irreversible_loss_fraction + 0.00008, 0, 0.18))

        # Cleaning recovery affects only the reversible portion of permeability
        # and decays after the cleaning event has passed.
        cleaning_recovery = last_cleaning_effectiveness_pct / 100 * np.exp(-hours_since_last_clean / 96)
        temperature_factor = temperature_correction(feed_temperature_c)
        permeability_lmh_bar = update_permeability(
            initial_permeability=config.baseline_permeability_lmh_bar,
            fouling_index=min(fouling_index * 0.72, 0.92),
            cleaning_recovery=float(np.clip(cleaning_recovery, 0, 0.85)),
            irreversible_loss_fraction=irreversible_loss_fraction,
        )
        permeability_lmh_bar *= temperature_factor
        normalised_permeability_pct = float(
            np.clip(
                100 * permeability_lmh_bar / config.baseline_permeability_lmh_bar,
                18,
                125,
            )
        )

        if normalised_permeability_pct < 58 and anomaly_type == "normal":
            anomaly_type = "permeability_decline"

        permeate_flow_m3h, concentrate_flow_m3h = estimate_stream_flows(
            feed_flow_m3h=feed_flow_m3h,
            recovery_rate_pct=recovery_rate_pct,
        )
        membrane_flux_lmh = permeate_flow_m3h * 1_000 / config.membrane_area_m2

        transmembrane_pressure_bar = estimate_transmembrane_pressure(
            required_flux_lmh=membrane_flux_lmh,
            permeability_lmh_bar=max(permeability_lmh_bar, 1.0),
            salinity_mg_l=feed_salinity_mg_l,
            fouling_index=fouling_index,
            feed_flow_m3h=feed_flow_m3h,
            suspended_solids_mg_l=feed_suspended_solids_mg_l,
        )
        if anomaly_type == "pressure_spike":
            transmembrane_pressure_bar += float(rng.uniform(0.8, 1.9))
        transmembrane_pressure_bar = float(np.clip(transmembrane_pressure_bar, 0.5, 7.5))

        pressure_drop_bar = float(np.clip(0.32 + 0.0032 * feed_flow_m3h + 0.45 * fouling_index, 0.25, 1.5))
        permeate_pressure_bar = 0.35
        inlet_pressure_bar = transmembrane_pressure_bar + permeate_pressure_bar + pressure_drop_bar / 2
        outlet_pressure_bar = transmembrane_pressure_bar + permeate_pressure_bar - pressure_drop_bar / 2

        pump_speed_pct = (
            38
            + 9.5 * transmembrane_pressure_bar
            + 0.105 * feed_flow_m3h
            + 6.5 * fouling_index
            + rng.normal(0, 1.8)
        )
        if anomaly_type == "pump_instability":
            pump_speed_pct += rng.normal(0, 10)
        pump_speed_pct = float(np.clip(pump_speed_pct, 35, 100))

        rejection_rate_pct = estimate_rejection_rate(
            base_rejection_pct=config.base_rejection_pct,
            fouling_index=fouling_index,
            transmembrane_pressure_bar=transmembrane_pressure_bar,
            feed_ph=feed_ph,
            anomaly_type=anomaly_type,
        )
        permeate_contaminant_mg_l = feed_contaminant_mg_l * (1 - rejection_rate_pct / 100)
        concentrate_contaminant_mg_l = (
            feed_contaminant_mg_l - permeate_contaminant_mg_l * recovery_rate_pct / 100
        ) / max(1 - recovery_rate_pct / 100, 0.05)

        lithium_recovery_pct = (
            76
            + 0.16 * recovery_rate_pct
            - 7.0 * abs(feed_ph - 7.15)
            - 8.5 * max(fouling_index - 0.45, 0)
            - 0.9 * max(transmembrane_pressure_bar - 3.8, 0)
            + rng.normal(0, 1.8)
        )
        if anomaly_type == "selectivity_loss":
            lithium_recovery_pct -= float(rng.uniform(12, 25))
        lithium_recovery_pct = float(np.clip(lithium_recovery_pct, 30, 94))
        selectivity_index = estimate_selectivity_index(
            lithium_recovery_pct=lithium_recovery_pct,
            contaminant_rejection_pct=rejection_rate_pct,
            anomaly_type=anomaly_type,
        )

        permeate_quality_pass = bool(
            permeate_contaminant_mg_l <= 3.8
            and 6.4 <= feed_ph <= 8.5
            and rejection_rate_pct >= 92
        )

        specific_energy_kwh_m3 = estimate_specific_energy(
            transmembrane_pressure_bar=transmembrane_pressure_bar,
            pump_speed_pct=pump_speed_pct,
            fouling_index=fouling_index,
            salinity_mg_l=feed_salinity_mg_l,
        )
        specific_energy_kwh_m3 += float(rng.normal(0, 0.035))
        specific_energy_kwh_m3 = float(np.clip(specific_energy_kwh_m3, 0.25, 3.4))
        energy_consumption_kwh = specific_energy_kwh_m3 * permeate_flow_m3h
        energy_cost_gbp_hr = energy_consumption_kwh * config.energy_price_gbp_kwh

        base_chemical_dose_mg_l = 4.5 + 0.015 * feed_salinity_mg_l / 10 + 0.04 * feed_suspended_solids_mg_l
        total_chemical_dose_mg_l = base_chemical_dose_mg_l + cleaning_chemical_dose_mg_l
        chemical_use_kg_hr = total_chemical_dose_mg_l * feed_flow_m3h / 1_000
        chemical_cost_gbp_hr = chemical_use_kg_hr * config.chemical_price_gbp_kg
        cleaning_cost_gbp_hr = 0.0
        if cip_event:
            cleaning_cost_gbp_hr = config.cip_fixed_cost_gbp
        elif backwash_event:
            cleaning_cost_gbp_hr = config.backwash_fixed_cost_gbp
        operating_cost_gbp_hr = energy_cost_gbp_hr + chemical_cost_gbp_hr + cleaning_cost_gbp_hr

        grid_carbon_kgco2e_kwh = 0.18 + 0.025 * np.cos(2 * np.pi * operating_day / 365)
        chemical_carbon_kgco2e_hr = chemical_use_kg_hr * 1.8
        carbon_intensity_kgco2e_hr = energy_consumption_kwh * grid_carbon_kgco2e_kwh + chemical_carbon_kgco2e_hr

        system_health_score = _calculate_health_score(
            transmembrane_pressure_bar=transmembrane_pressure_bar,
            normalised_permeability_pct=normalised_permeability_pct,
            fouling_index=fouling_index,
            specific_energy_kwh_m3=specific_energy_kwh_m3,
            permeate_quality_pass=permeate_quality_pass,
            anomaly_type=anomaly_type,
        )
        performance_state = _performance_state(system_health_score)
        anomaly_flag = bool(anomaly_type != "normal")
        recommended_action = _recommended_action(
            anomaly_type=anomaly_type,
            cip_required=bool(cip_required),
            permeate_quality_pass=permeate_quality_pass,
            system_health_score=system_health_score,
        )

        rows.append(
            {
                "timestamp": timestamp,
                "operating_day": operating_day,
                "hour": hour,
                "day_of_week": day_of_week,
                "month": month,
                "feed_flow_m3h": feed_flow_m3h,
                "feed_temperature_c": feed_temperature_c,
                "feed_ph": feed_ph,
                "feed_conductivity_us_cm": feed_conductivity_us_cm,
                "feed_turbidity_ntu": feed_turbidity_ntu,
                "feed_suspended_solids_mg_l": feed_suspended_solids_mg_l,
                "feed_contaminant_mg_l": feed_contaminant_mg_l,
                "feed_lithium_mg_l": feed_lithium_mg_l,
                "feed_salinity_mg_l": feed_salinity_mg_l,
                "membrane_area_m2": config.membrane_area_m2,
                "permeate_flow_m3h": permeate_flow_m3h,
                "concentrate_flow_m3h": concentrate_flow_m3h,
                "recovery_rate_pct": recovery_rate_pct,
                "membrane_flux_lmh": membrane_flux_lmh,
                "crossflow_velocity_ms": crossflow_velocity_ms,
                "inlet_pressure_bar": inlet_pressure_bar,
                "outlet_pressure_bar": outlet_pressure_bar,
                "transmembrane_pressure_bar": transmembrane_pressure_bar,
                "pump_speed_pct": pump_speed_pct,
                "baseline_permeability_lmh_bar": config.baseline_permeability_lmh_bar,
                "permeability_lmh_bar": permeability_lmh_bar,
                "normalised_permeability_pct": normalised_permeability_pct,
                "rejection_rate_pct": rejection_rate_pct,
                "selectivity_index": selectivity_index,
                "permeate_contaminant_mg_l": permeate_contaminant_mg_l,
                "concentrate_contaminant_mg_l": concentrate_contaminant_mg_l,
                "lithium_recovery_pct": lithium_recovery_pct,
                "permeate_quality_pass": permeate_quality_pass,
                "fouling_index": fouling_index,
                "fouling_rate": fouling_rate,
                "hours_since_last_clean": hours_since_last_clean,
                "backwash_frequency_hr": backwash_frequency_hr,
                "cip_required": bool(cip_required),
                "cip_event": cip_event,
                "cleaning_effectiveness_pct": cleaning_effectiveness_pct,
                "cleaning_chemical_dose_mg_l": cleaning_chemical_dose_mg_l,
                "specific_energy_kwh_m3": specific_energy_kwh_m3,
                "energy_consumption_kwh": energy_consumption_kwh,
                "energy_cost_gbp_hr": energy_cost_gbp_hr,
                "chemical_cost_gbp_hr": chemical_cost_gbp_hr,
                "cleaning_cost_gbp_hr": cleaning_cost_gbp_hr,
                "operating_cost_gbp_hr": operating_cost_gbp_hr,
                "carbon_intensity_kgco2e_hr": carbon_intensity_kgco2e_hr,
                "system_health_score": system_health_score,
                "performance_state": performance_state,
                "anomaly_flag": anomaly_flag,
                "anomaly_type": anomaly_type,
                "recommended_action": recommended_action,
            }
        )

    data = pd.DataFrame(rows)

    if save_csv:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DATA_RAW_DIR / RAW_DATA_FILENAME
        data.to_csv(output_path, index=False)

    return data


if __name__ == "__main__":
    generate_synthetic_dataset()
