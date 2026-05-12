"""Feature engineering for membrane digital twin models.

This module converts the raw synthetic membrane process dataset into a
model-ready table for flux prediction, permeability forecasting, quality
prediction, anomaly detection, optimisation, and health scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR


RAW_DATA_FILENAME = "synthetic_membrane_process_data.csv"
PROCESSED_DATA_FILENAME = "model_ready_membrane_data.csv"

ROLLING_AVERAGE_COLUMNS = [
    "membrane_flux_lmh",
    "transmembrane_pressure_bar",
    "permeability_lmh_bar",
    "feed_turbidity_ntu",
    "feed_suspended_solids_mg_l",
    "specific_energy_kwh_m3",
]

LAG_FEATURE_COLUMNS = [
    "membrane_flux_lmh",
    "transmembrane_pressure_bar",
    "fouling_index",
    "normalised_permeability_pct",
    "rejection_rate_pct",
]

DEFAULT_ROLLING_WINDOWS_HR = (6, 24)
DEFAULT_LAG_PERIODS_HR = (1, 6, 24)
CATEGORICAL_COLUMNS = ["anomaly_type", "performance_state"]
NON_MODEL_COLUMNS = ["recommended_action"]


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw synthetic membrane process dataset.

    Args:
        path: Optional path to a raw CSV file. Defaults to
            ``data/raw/synthetic_membrane_process_data.csv``.

    Returns:
        DataFrame with ``timestamp`` parsed as a datetime column.
    """
    raw_path = Path(path) if path is not None else DATA_RAW_DIR / RAW_DATA_FILENAME
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run src.data_generator first."
        )

    return pd.read_csv(raw_path, parse_dates=["timestamp"])


def sort_by_timestamp(data: pd.DataFrame) -> pd.DataFrame:
    """Sort observations chronologically and reset the row index."""
    if "timestamp" not in data.columns:
        raise KeyError("Expected a timestamp column in the membrane dataset.")

    sorted_data = data.copy()
    sorted_data["timestamp"] = pd.to_datetime(sorted_data["timestamp"])
    return sorted_data.sort_values("timestamp").reset_index(drop=True)


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Extract reusable calendar features from the timestamp column."""
    featured = sort_by_timestamp(data)
    timestamp = featured["timestamp"]

    featured["hour"] = timestamp.dt.hour
    featured["day_of_week"] = timestamp.dt.dayofweek
    featured["month"] = timestamp.dt.month
    featured["operating_week"] = ((featured["operating_day"] - 1) // 7 + 1).astype(int)
    featured["timestamp_unix"] = timestamp.astype("int64") // 10**9

    return featured


def add_rolling_average_features(
    data: pd.DataFrame,
    columns: Iterable[str] = ROLLING_AVERAGE_COLUMNS,
    windows_hr: Iterable[int] = DEFAULT_ROLLING_WINDOWS_HR,
) -> pd.DataFrame:
    """Add rolling average features for key process measurements.

    Rolling means use chronological row order. The default windows capture
    short-term process dynamics over 6 hours and shift-level behaviour over
    24 hours.
    """
    featured = data.copy()
    for column in columns:
        if column not in featured.columns:
            raise KeyError(f"Missing required rolling feature column: {column}")
        for window in windows_hr:
            if window <= 0:
                raise ValueError("Rolling windows must be positive integers.")
            feature_name = f"{column}_rolling_{window}h_mean"
            featured[feature_name] = featured[column].rolling(window=window).mean()
    return featured


def add_lag_features(
    data: pd.DataFrame,
    columns: Iterable[str] = LAG_FEATURE_COLUMNS,
    lag_periods_hr: Iterable[int] = DEFAULT_LAG_PERIODS_HR,
) -> pd.DataFrame:
    """Add lagged process features for time-series modelling.

    The lag features let downstream models learn persistence, delayed fouling
    effects, and recent membrane performance trends.
    """
    featured = data.copy()
    for column in columns:
        if column not in featured.columns:
            raise KeyError(f"Missing required lag feature column: {column}")
        for lag in lag_periods_hr:
            if lag <= 0:
                raise ValueError("Lag periods must be positive integers.")
            feature_name = f"{column}_lag_{lag}h"
            featured[feature_name] = featured[column].shift(lag)
    return featured


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create engineering ratios and interaction features.

    These features encode simple process relationships: pressure per unit flux,
    fouling-pressure compounding, and measured energy intensity per cubic metre
    of permeate.
    """
    featured = data.copy()

    flux = featured["membrane_flux_lmh"].replace(0, np.nan)
    permeate_flow = featured["permeate_flow_m3h"].replace(0, np.nan)

    featured["pressure_flux_ratio"] = featured["transmembrane_pressure_bar"] / flux
    featured["fouling_pressure_interaction"] = (
        featured["fouling_index"] * featured["transmembrane_pressure_bar"]
    )
    featured["energy_per_m3"] = featured["energy_consumption_kwh"] / permeate_flow

    return featured


def encode_categorical_features(
    data: pd.DataFrame,
    categorical_columns: Iterable[str] = CATEGORICAL_COLUMNS,
) -> pd.DataFrame:
    """One-hot encode categorical process state columns."""
    featured = data.copy()
    missing_columns = [column for column in categorical_columns if column not in featured.columns]
    if missing_columns:
        raise KeyError(f"Missing categorical columns: {missing_columns}")

    return pd.get_dummies(
        featured,
        columns=list(categorical_columns),
        prefix=list(categorical_columns),
        dtype=int,
    )


def select_numerical_features(
    data: pd.DataFrame,
    keep_timestamp: bool = True,
) -> pd.DataFrame:
    """Select numerical model features and optionally retain timestamp.

    Text columns such as operator recommendations are excluded from the modelling
    table. Boolean indicators are converted to integer flags.
    """
    featured = data.drop(columns=[column for column in NON_MODEL_COLUMNS if column in data.columns])
    bool_columns = featured.select_dtypes(include=["bool"]).columns
    featured[bool_columns] = featured[bool_columns].astype(int)

    numerical = featured.select_dtypes(include=[np.number]).copy()
    if keep_timestamp and "timestamp" in featured.columns:
        numerical.insert(0, "timestamp", featured["timestamp"])

    return numerical


def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values created by rolling windows, lags, and ratios.

    Time-series features are forward-filled and backward-filled so the first
    rows with lag or rolling gaps remain available for model training.
    """
    cleaned = data.copy()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    return cleaned.ffill().bfill()


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build the full model-ready feature table from raw process data."""
    featured = add_time_features(data)
    featured = add_rolling_average_features(featured)
    featured = add_lag_features(featured)
    featured = add_derived_features(featured)
    featured = encode_categorical_features(featured)
    featured = select_numerical_features(featured, keep_timestamp=False)
    featured = handle_missing_values(featured)
    return featured


def save_processed_data(
    data: pd.DataFrame,
    path: str | Path | None = None,
) -> Path:
    """Save the processed model-ready dataset to CSV and return the path."""
    output_path = Path(path) if path is not None else DATA_PROCESSED_DIR / PROCESSED_DATA_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return output_path


def prepare_model_ready_dataset(
    raw_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load raw data, build features, save the processed dataset, and return it."""
    raw_data = load_raw_data(raw_path)
    model_ready_data = build_features(raw_data)
    save_processed_data(model_ready_data, output_path)
    return model_ready_data


if __name__ == "__main__":
    prepare_model_ready_dataset()
