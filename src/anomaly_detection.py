"""Anomaly detection for membrane separation operations.

Isolation Forest is used as an early-warning layer for the digital twin. It can
flag unusual combinations of flux, pressure, fouling, permeability, feed quality,
energy intensity and selectivity before a single threshold alarm would fire.
This supports earlier investigation of fouling, pressure spikes, sensor drift
and selectivity loss.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_RAW_DIR, FIGURE_DIR, MODEL_DIR
from src.data_generator import RAW_DATA_FILENAME, generate_synthetic_dataset
from src.model_training_utils import format_project_path, update_report_section


ANOMALY_FEATURES = [
    "membrane_flux_lmh",
    "transmembrane_pressure_bar",
    "permeability_lmh_bar",
    "normalised_permeability_pct",
    "fouling_index",
    "feed_turbidity_ntu",
    "feed_suspended_solids_mg_l",
    "specific_energy_kwh_m3",
    "rejection_rate_pct",
    "selectivity_index",
    "recovery_rate_pct",
]

MODEL_FILENAME = "anomaly_detector.pkl"


def load_raw_process_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load raw membrane process data, generating it if missing."""
    raw_path = Path(path) if path is not None else DATA_RAW_DIR / RAW_DATA_FILENAME
    if not raw_path.exists():
        generate_synthetic_dataset(save_csv=True)

    data = pd.read_csv(raw_path, parse_dates=["timestamp"])
    return data.sort_values("timestamp").reset_index(drop=True)


def validate_anomaly_columns(data: pd.DataFrame) -> None:
    """Validate that required anomaly detection features are available."""
    required_columns = set(ANOMALY_FEATURES + ["timestamp", "anomaly_flag", "anomaly_type"])
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise KeyError(f"Missing required anomaly detection columns: {missing_columns}")


def build_anomaly_detector(contamination: float = 0.10, random_state: int = 42) -> Pipeline:
    """Create a scaled Isolation Forest anomaly detection pipeline."""
    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5.")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=300,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_anomaly_detector(
    data: pd.DataFrame,
    contamination: float = 0.10,
    random_state: int = 42,
) -> Pipeline:
    """Fit the Isolation Forest model on membrane operating features."""
    validate_anomaly_columns(data)
    model = build_anomaly_detector(contamination=contamination, random_state=random_state)
    model.fit(data[ANOMALY_FEATURES])
    return model


def detect_anomalies(data: pd.DataFrame, model: Pipeline | None = None) -> pd.Series:
    """Detect abnormal membrane behaviour and return boolean anomaly labels."""
    validate_anomaly_columns(data)
    detector = model if model is not None else fit_anomaly_detector(data)
    predictions = detector.predict(data[ANOMALY_FEATURES])
    return pd.Series(predictions == -1, index=data.index, name="detected_anomaly")


def evaluate_anomaly_detection(
    true_labels: pd.Series,
    detected_labels: pd.Series,
) -> dict[str, float | list[list[int]]]:
    """Compare Isolation Forest detections against synthetic anomaly flags."""
    y_true = true_labels.astype(int)
    y_pred = detected_labels.astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).astype(int).tolist(),
    }


def save_anomaly_detector(bundle: dict[str, Any], filename: str = MODEL_FILENAME) -> Path:
    """Save the anomaly detector model bundle to the models directory."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / filename
    with output_path.open("wb") as file:
        pickle.dump(bundle, file)
    return output_path


def _save_current_figure(path: Path) -> Path:
    """Save the current Matplotlib figure with consistent portfolio styling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    return path


def plot_anomaly_count_by_type(data: pd.DataFrame) -> Path:
    """Save a bar chart showing synthetic anomaly counts by type."""
    counts = data.loc[data["anomaly_type"] != "normal", "anomaly_type"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    counts.sort_values().plot(kind="barh", ax=ax, color="#3973ac")
    ax.set_title("Synthetic Anomaly Count by Type")
    ax.set_xlabel("Hourly observations")
    ax.set_ylabel("Anomaly type")
    ax.grid(axis="x", alpha=0.25)
    return _save_current_figure(FIGURE_DIR / "anomaly_count_by_type.png")


def plot_anomaly_timeline(data: pd.DataFrame) -> Path:
    """Save a timeline comparing synthetic and detected anomaly events."""
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(data["timestamp"], data["system_health_score"], color="#566573", linewidth=1.0)
    synthetic = data[data["anomaly_flag"]]
    detected = data[data["detected_anomaly"]]
    ax.scatter(
        synthetic["timestamp"],
        synthetic["system_health_score"],
        s=10,
        color="#c0392b",
        label="Synthetic anomaly",
        alpha=0.65,
    )
    ax.scatter(
        detected["timestamp"],
        detected["system_health_score"],
        s=14,
        facecolors="none",
        edgecolors="#1f77b4",
        label="Isolation Forest detection",
        alpha=0.85,
    )
    ax.set_title("Anomaly Timeline and System Health")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("System health score")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    return _save_current_figure(FIGURE_DIR / "anomaly_timeline.png")


def plot_tmp_and_flux_during_anomalies(data: pd.DataFrame) -> Path:
    """Save TMP and flux trends with detected anomaly markers."""
    fig, ax_pressure = plt.subplots(figsize=(13, 5))
    ax_flux = ax_pressure.twinx()

    ax_pressure.plot(
        data["timestamp"],
        data["transmembrane_pressure_bar"],
        color="#8e44ad",
        linewidth=0.9,
        label="TMP",
    )
    ax_flux.plot(
        data["timestamp"],
        data["membrane_flux_lmh"],
        color="#16a085",
        linewidth=0.9,
        alpha=0.75,
        label="Flux",
    )

    anomalies = data[data["detected_anomaly"]]
    ax_pressure.scatter(
        anomalies["timestamp"],
        anomalies["transmembrane_pressure_bar"],
        s=12,
        color="#d35400",
        label="Detected anomaly",
        alpha=0.7,
    )
    ax_pressure.set_title("TMP and Flux During Detected Anomaly Events")
    ax_pressure.set_xlabel("Timestamp")
    ax_pressure.set_ylabel("Transmembrane pressure (bar)")
    ax_flux.set_ylabel("Membrane flux (LMH)")

    pressure_handles, pressure_labels = ax_pressure.get_legend_handles_labels()
    flux_handles, flux_labels = ax_flux.get_legend_handles_labels()
    ax_pressure.legend(pressure_handles + flux_handles, pressure_labels + flux_labels, loc="upper left")
    ax_pressure.grid(alpha=0.25)
    return _save_current_figure(FIGURE_DIR / "tmp_and_flux_during_anomalies.png")


def plot_permeability_decline_during_fouling(data: pd.DataFrame) -> Path:
    """Save permeability and fouling trends during fouling-related events."""
    fig, ax_perm = plt.subplots(figsize=(13, 5))
    ax_fouling = ax_perm.twinx()

    ax_perm.plot(
        data["timestamp"],
        data["normalised_permeability_pct"],
        color="#2c7fb8",
        linewidth=0.95,
        label="Normalised permeability",
    )
    ax_fouling.plot(
        data["timestamp"],
        data["fouling_index"],
        color="#7f8c8d",
        linewidth=0.9,
        alpha=0.75,
        label="Fouling index",
    )

    fouling_events = data[data["anomaly_type"].isin(["rapid_fouling", "permeability_decline", "cleaning_failure"])]
    ax_perm.scatter(
        fouling_events["timestamp"],
        fouling_events["normalised_permeability_pct"],
        s=12,
        color="#c0392b",
        label="Fouling-related event",
        alpha=0.75,
    )
    ax_perm.set_title("Permeability Decline During Fouling Events")
    ax_perm.set_xlabel("Timestamp")
    ax_perm.set_ylabel("Normalised permeability (%)")
    ax_fouling.set_ylabel("Fouling index")

    perm_handles, perm_labels = ax_perm.get_legend_handles_labels()
    fouling_handles, fouling_labels = ax_fouling.get_legend_handles_labels()
    ax_perm.legend(perm_handles + fouling_handles, perm_labels + fouling_labels, loc="lower left")
    ax_perm.grid(alpha=0.25)
    return _save_current_figure(FIGURE_DIR / "permeability_decline_during_fouling_events.png")


def generate_anomaly_charts(data: pd.DataFrame) -> list[Path]:
    """Generate all anomaly detection diagnostic charts."""
    return [
        plot_anomaly_count_by_type(data),
        plot_anomaly_timeline(data),
        plot_tmp_and_flux_during_anomalies(data),
        plot_permeability_decline_during_fouling(data),
    ]


def update_anomaly_detection_report(
    metrics: dict[str, float | list[list[int]]],
    model_path: Path,
    figure_paths: list[Path],
) -> Path:
    """Append anomaly detection metrics and charts to the performance report."""
    figures = "\n".join(f"- `{format_project_path(path)}`" for path in figure_paths)
    body = (
        "Anomaly detection supports early warning by flagging unusual joint "
        "patterns across flux, pressure, permeability, fouling, feed quality, "
        "energy intensity and selectivity. These warnings can help operators "
        "investigate fouling, pressure spikes, sensor drift and selectivity loss "
        "before they become sustained process failures.\n\n"
        f"Saved model: `{format_project_path(model_path)}`\n\n"
        "| Metric | Value |\n"
        "|---|---:|\n"
        f"| Precision | {metrics['precision']:.4f} |\n"
        f"| Recall | {metrics['recall']:.4f} |\n"
        f"| F1-score | {metrics['F1']:.4f} |\n"
        f"| Confusion matrix | `{metrics['confusion_matrix']}` |\n\n"
        "Generated figures:\n"
        f"{figures}"
    )
    return update_report_section("Anomaly Detection", body)


def run_anomaly_detection_pipeline(
    raw_path: str | Path | None = None,
    contamination: float = 0.10,
) -> dict[str, Any]:
    """Train, evaluate, save and visualise the anomaly detection pipeline."""
    data = load_raw_process_data(raw_path)
    model = fit_anomaly_detector(data, contamination=contamination)
    detected_anomalies = detect_anomalies(data, model=model)
    data = data.copy()
    data["detected_anomaly"] = detected_anomalies
    data["anomaly_score"] = -model.decision_function(data[ANOMALY_FEATURES])

    metrics = evaluate_anomaly_detection(data["anomaly_flag"], data["detected_anomaly"])
    figure_paths = generate_anomaly_charts(data)

    model_bundle = {
        "task": "membrane_system_anomaly_detection",
        "model": model,
        "feature_columns": ANOMALY_FEATURES,
        "contamination": contamination,
        "metrics": metrics,
        "figure_paths": [str(path) for path in figure_paths],
        "data_rows": len(data),
    }
    model_path = save_anomaly_detector(model_bundle)
    update_anomaly_detection_report(metrics=metrics, model_path=model_path, figure_paths=figure_paths)

    return {
        "model_path": model_path,
        "metrics": metrics,
        "figure_paths": figure_paths,
        "detected_anomaly_count": int(data["detected_anomaly"].sum()),
        "synthetic_anomaly_count": int(data["anomaly_flag"].sum()),
    }


if __name__ == "__main__":
    result = run_anomaly_detection_pipeline()
    print(f"Saved anomaly detector to {result['model_path']}")
    print(result["metrics"])
