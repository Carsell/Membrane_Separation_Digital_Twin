# Membrane Digital Twin Model Performance Summary

## Flux Prediction

_Last updated: 2026-05-12 05:13 UTC_

Flux prediction supports productivity monitoring by estimating expected membrane throughput from feed conditions, operating pressure, fouling state and recent process history.

Saved model: `models/flux_prediction_model.pkl`

Best model: **Linear Regression**

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.1959 | 0.2590 | 0.9942 |
| Random Forest | 0.5118 | 0.6356 | 0.9651 |
| Gradient Boosting | 0.4552 | 0.5504 | 0.9739 |

## Permeability Prediction

_Last updated: 2026-05-12 05:13 UTC_

Permeability prediction supports fouling and cleaning decisions by forecasting loss of hydraulic performance before it becomes a severe operational constraint.

Saved model: `models/permeability_model.pkl`

Best model: **Linear Regression**

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.3925 | 0.5200 | 0.9796 |
| Random Forest | 4.5713 | 5.2372 | -1.0734 |
| Gradient Boosting | 4.3516 | 5.0243 | -0.9082 |

## Permeate Quality Prediction

_Last updated: 2026-05-12 05:14 UTC_

Permeate quality prediction supports separation performance monitoring by estimating contaminant breakthrough and pass/fail risk from feed quality, membrane state and operating conditions.

Saved model: `models/permeate_quality_model.pkl`

Best regression model: **Random Forest**

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.0350 | 0.1002 | 0.9741 |
| Random Forest | 0.0074 | 0.0250 | 0.9984 |
| Gradient Boosting | 0.0138 | 0.0527 | 0.9928 |

Best classification model: **Logistic Regression**

| Model | Accuracy | Precision | Recall | F1 | Confusion Matrix |
|---|---:|---:|---:|---:|---|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[21, 0], [0, 1731]]` |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[21, 0], [0, 1731]]` |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[21, 0], [0, 1731]]` |

## Anomaly Detection

_Last updated: 2026-05-12 05:14 UTC_

Anomaly detection supports early warning by flagging unusual joint patterns across flux, pressure, permeability, fouling, feed quality, energy intensity and selectivity. These warnings can help operators investigate fouling, pressure spikes, sensor drift and selectivity loss before they become sustained process failures.

Saved model: `models/anomaly_detector.pkl`

| Metric | Value |
|---|---:|
| Precision | 0.4566 |
| Recall | 0.4410 |
| F1-score | 0.4487 |
| Confusion matrix | `[[7377, 476], [507, 400]]` |

Generated figures:
- `reports/figures/anomaly_count_by_type.png`
- `reports/figures/anomaly_timeline.png`
- `reports/figures/tmp_and_flux_during_anomalies.png`
- `reports/figures/permeability_decline_during_fouling_events.png`

