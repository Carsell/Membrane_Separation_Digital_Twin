"""Shared utilities for membrane digital twin model training scripts."""

from __future__ import annotations

import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.config import DATA_PROCESSED_DIR, MODEL_DIR, ROOT_DIR
from src.feature_engineering import PROCESSED_DATA_FILENAME, prepare_model_ready_dataset


REPORT_PATH = ROOT_DIR / "reports" / "model_performance_summary.md"


def format_project_path(path: Path) -> str:
    """Format project paths relative to the repository root for portable reports."""
    try:
        return str(path.resolve().relative_to(ROOT_DIR.resolve()))
    except ValueError:
        return str(path)


def load_model_ready_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the processed model-ready dataset, creating it if needed."""
    processed_path = Path(path) if path is not None else DATA_PROCESSED_DIR / PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        prepare_model_ready_dataset(output_path=processed_path)
    return pd.read_csv(processed_path)


def time_based_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
    time_column: str = "timestamp_unix",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically into train and test periods."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if time_column not in data.columns:
        raise KeyError(f"Expected time column '{time_column}' for chronological split.")

    ordered = data.sort_values(time_column).reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_size))
    if split_index <= 0 or split_index >= len(ordered):
        raise ValueError("Not enough rows for the requested time-based split.")
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def build_feature_matrix(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_columns: list[str],
    leakage_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build aligned train and test feature matrices after dropping targets."""
    excluded = set(target_columns)
    if leakage_columns:
        excluded.update(leakage_columns)

    feature_columns = [
        column
        for column in train_data.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(train_data[column])
    ]
    return train_data[feature_columns], test_data[feature_columns], feature_columns


def evaluate_regression_model(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Evaluate a regression model using MAE, RMSE and R2."""
    predictions = model.predict(x_test)
    return {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }


def evaluate_classification_model(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | list[list[int]]]:
    """Evaluate a classifier using common binary classification metrics."""
    predictions = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "F1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).astype(int).tolist(),
    }


def save_pickle_bundle(bundle: dict[str, Any], filename: str) -> Path:
    """Persist a trained model bundle to the models directory."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / filename
    with output_path.open("wb") as file:
        pickle.dump(bundle, file)
    return output_path


def regression_results_to_markdown(results: dict[str, dict[str, float]]) -> str:
    """Format regression metrics as a Markdown table."""
    lines = ["| Model | MAE | RMSE | R2 |", "|---|---:|---:|---:|"]
    for model_name, metrics in results.items():
        lines.append(
            f"| {model_name} | {metrics['MAE']:.4f} | {metrics['RMSE']:.4f} | {metrics['R2']:.4f} |"
        )
    return "\n".join(lines)


def classification_results_to_markdown(results: dict[str, dict[str, Any]]) -> str:
    """Format classification metrics as a Markdown table."""
    lines = ["| Model | Accuracy | Precision | Recall | F1 | Confusion Matrix |", "|---|---:|---:|---:|---:|---|"]
    for model_name, metrics in results.items():
        lines.append(
            "| "
            f"{model_name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['F1']:.4f} | `{metrics['confusion_matrix']}` |"
        )
    return "\n".join(lines)


def update_report_section(section_title: str, section_body: str) -> Path:
    """Create or replace a model-performance section in the summary report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = "# Membrane Digital Twin Model Performance Summary\n\n"
    section_heading = f"## {section_title}"
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    new_section = f"{section_heading}\n\n_Last updated: {timestamp}_\n\n{section_body.strip()}\n"

    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text()
    else:
        report = header

    if not report.startswith("# Membrane Digital Twin Model Performance Summary"):
        report = header + report

    start = report.find(section_heading)
    if start == -1:
        report = report.rstrip() + "\n\n" + new_section + "\n"
    else:
        next_start = report.find("\n## ", start + 1)
        if next_start == -1:
            report = report[:start].rstrip() + "\n\n" + new_section + "\n"
        else:
            report = report[:start].rstrip() + "\n\n" + new_section + "\n" + report[next_start:].lstrip()

    REPORT_PATH.write_text(report)
    return REPORT_PATH


def best_regression_model_name(results: dict[str, dict[str, float]]) -> str:
    """Select the regression model with the highest R2, breaking ties by RMSE."""
    return max(results, key=lambda name: (results[name]["R2"], -results[name]["RMSE"]))


def best_classification_model_name(results: dict[str, dict[str, Any]]) -> str:
    """Select the classifier with the highest F1 score, breaking ties by recall."""
    return max(results, key=lambda name: (results[name]["F1"], results[name]["recall"]))
