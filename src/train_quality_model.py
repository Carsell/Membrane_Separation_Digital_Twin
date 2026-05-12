"""Train permeate quality prediction models.

Permeate quality prediction supports separation performance monitoring in the
digital twin by estimating contaminant breakthrough risk and whether permeate is
likely to pass quality limits under current process conditions.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model_training_utils import (
    best_classification_model_name,
    best_regression_model_name,
    build_feature_matrix,
    classification_results_to_markdown,
    evaluate_classification_model,
    evaluate_regression_model,
    format_project_path,
    load_model_ready_data,
    regression_results_to_markdown,
    save_pickle_bundle,
    time_based_train_test_split,
    update_report_section,
)


REGRESSION_TARGET = "permeate_contaminant_mg_l"
CLASSIFICATION_TARGET = "permeate_quality_pass"
MODEL_FILENAME = "permeate_quality_model.pkl"


def _build_regression_models() -> dict[str, Any]:
    """Create candidate regressors for permeate contaminant concentration."""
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


def _build_classification_models() -> dict[str, Any]:
    """Create candidate classifiers for permeate quality pass/fail status."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }


def train_quality_model() -> dict[str, Any]:
    """Train permeate quality regression and classification models."""
    data = load_model_ready_data()
    train_data, test_data = time_based_train_test_split(data)

    # Do not let the pass/fail classifier see the contaminant target directly;
    # it should learn quality risk from feed, operating and membrane-state data.
    leakage_columns = [
        "concentrate_contaminant_mg_l",
        "system_health_score",
        "performance_state_degraded",
        "performance_state_healthy",
        "performance_state_watch",
    ]

    x_train_reg, x_test_reg, regression_features = build_feature_matrix(
        train_data=train_data,
        test_data=test_data,
        target_columns=[REGRESSION_TARGET, CLASSIFICATION_TARGET],
        leakage_columns=leakage_columns,
    )
    y_train_reg = train_data[REGRESSION_TARGET]
    y_test_reg = test_data[REGRESSION_TARGET]

    regression_models = _build_regression_models()
    regression_results: dict[str, dict[str, float]] = {}
    for model_name, model in regression_models.items():
        model.fit(x_train_reg, y_train_reg)
        regression_results[model_name] = evaluate_regression_model(model, x_test_reg, y_test_reg)

    classification_leakage_columns = leakage_columns + [REGRESSION_TARGET]
    x_train_clf, x_test_clf, classification_features = build_feature_matrix(
        train_data=train_data,
        test_data=test_data,
        target_columns=[CLASSIFICATION_TARGET],
        leakage_columns=classification_leakage_columns,
    )
    y_train_clf = train_data[CLASSIFICATION_TARGET].astype(int)
    y_test_clf = test_data[CLASSIFICATION_TARGET].astype(int)

    classification_models = _build_classification_models()
    classification_results: dict[str, dict[str, Any]] = {}
    for model_name, model in classification_models.items():
        model.fit(x_train_clf, y_train_clf)
        classification_results[model_name] = evaluate_classification_model(model, x_test_clf, y_test_clf)

    best_regression_name = best_regression_model_name(regression_results)
    best_classification_name = best_classification_model_name(classification_results)
    model_bundle = {
        "task": "permeate_quality_prediction",
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "best_regression_model_name": best_regression_name,
        "best_classification_model_name": best_classification_name,
        "regression_model": regression_models[best_regression_name],
        "classification_model": classification_models[best_classification_name],
        "regression_metrics": regression_results,
        "classification_metrics": classification_results,
        "regression_feature_columns": regression_features,
        "classification_feature_columns": classification_features,
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "split_strategy": "time_based_80_20",
    }
    model_path = save_pickle_bundle(model_bundle, MODEL_FILENAME)

    report_body = (
        "Permeate quality prediction supports separation performance monitoring "
        "by estimating contaminant breakthrough and pass/fail risk from feed "
        "quality, membrane state and operating conditions.\n\n"
        f"Saved model: `{format_project_path(model_path)}`\n\n"
        f"Best regression model: **{best_regression_name}**\n\n"
        f"{regression_results_to_markdown(regression_results)}\n\n"
        f"Best classification model: **{best_classification_name}**\n\n"
        f"{classification_results_to_markdown(classification_results)}"
    )
    update_report_section("Permeate Quality Prediction", report_body)

    return model_bundle


if __name__ == "__main__":
    train_quality_model()
