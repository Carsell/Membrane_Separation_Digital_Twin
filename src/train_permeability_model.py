"""Train permeability-decline forecasting models.

Permeability prediction supports fouling and cleaning decisions in the digital
twin by estimating membrane condition from recent operating history, feed
quality and cleaning activity.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model_training_utils import (
    best_regression_model_name,
    build_feature_matrix,
    evaluate_regression_model,
    format_project_path,
    load_model_ready_data,
    regression_results_to_markdown,
    save_pickle_bundle,
    time_based_train_test_split,
    update_report_section,
)


TARGET_COLUMN = "normalised_permeability_pct"
MODEL_FILENAME = "permeability_model.pkl"


def _build_regression_models() -> dict[str, Any]:
    """Create candidate regressors for normalised permeability prediction."""
    return {
        "Linear Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }


def train_permeability_model() -> dict[str, Any]:
    """Train and evaluate permeability regressors using a time-based split."""
    data = load_model_ready_data()
    train_data, test_data = time_based_train_test_split(data)

    # Current permeability is a direct component of normalised permeability, so
    # it is excluded. Lagged permeability features remain useful for forecasting.
    leakage_columns = [
        "permeability_lmh_bar",
        "baseline_permeability_lmh_bar",
        "permeability_lmh_bar_rolling_6h_mean",
        "permeability_lmh_bar_rolling_24h_mean",
    ]
    x_train, x_test, feature_columns = build_feature_matrix(
        train_data=train_data,
        test_data=test_data,
        target_columns=[TARGET_COLUMN],
        leakage_columns=leakage_columns,
    )
    y_train = train_data[TARGET_COLUMN]
    y_test = test_data[TARGET_COLUMN]

    models = _build_regression_models()
    results: dict[str, dict[str, float]] = {}
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        results[model_name] = evaluate_regression_model(model, x_test, y_test)

    best_model_name = best_regression_model_name(results)
    model_bundle = {
        "task": "normalised_permeability_prediction",
        "target": TARGET_COLUMN,
        "best_model_name": best_model_name,
        "model": models[best_model_name],
        "all_model_metrics": results,
        "feature_columns": feature_columns,
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "split_strategy": "time_based_80_20",
    }
    model_path = save_pickle_bundle(model_bundle, MODEL_FILENAME)

    report_body = (
        "Permeability prediction supports fouling and cleaning decisions by "
        "forecasting loss of hydraulic performance before it becomes a severe "
        "operational constraint.\n\n"
        f"Saved model: `{format_project_path(model_path)}`\n\n"
        f"Best model: **{best_model_name}**\n\n"
        f"{regression_results_to_markdown(results)}"
    )
    update_report_section("Permeability Prediction", report_body)

    return model_bundle


if __name__ == "__main__":
    train_permeability_model()
