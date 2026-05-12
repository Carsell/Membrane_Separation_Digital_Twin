# Methodology

This document explains the project workflow from engineering assumptions through synthetic data, modelling, anomaly detection, optimisation and dashboarding.

## 1. Project Framing

The Membrane Separation Digital Twin is a portfolio prototype for an advanced membrane separation process. The goal is to show how a data scientist can combine process engineering logic with Python analytics.

The project is inspired by public concepts in membrane filtration, desalination, industrial water treatment and resource recovery. It does not use proprietary Evove data and does not claim to model Evove technology.

## 2. Synthetic Data Generation

The raw dataset is generated in `src/data_generator.py`.

The generator simulates 365 days of hourly operation and includes:

- feed flow variation by time of day and schedule
- seasonal and random feed temperature changes
- pH stability with occasional drift
- feed quality shocks
- turbidity and suspended solids effects
- fouling accumulation
- backwash and CIP events
- incomplete cleaning recovery
- permeability decline
- pressure, flux and energy relationships
- anomaly events and recommended actions

The data is physics-informed because the columns are not independent. Feed quality affects fouling. Fouling affects permeability. Permeability and pressure affect flux. Pressure and pump speed affect energy. Fouling, pressure, pH and anomalies affect rejection and selectivity.

## 3. Membrane Simulation Assumptions

The helper functions in `src/membrane_simulation.py` encode simplified membrane engineering logic:

- flux is related to permeability and transmembrane pressure
- temperature affects viscosity and apparent permeability
- salinity can reduce effective driving force through osmotic pressure effects
- recovery converts feed flow into permeate and concentrate flow
- TMP increases with hydraulic resistance, fouling and solids loading
- energy intensity increases when pressure, pump speed or fouling increase

The aim is not to replicate a real plant exactly. The aim is to produce realistic cause-and-effect behaviour suitable for a portfolio digital twin.

## 4. Fouling and Cleaning Logic

The fouling model in `src/fouling_model.py` represents the gradual accumulation of membrane resistance.

Fouling accelerates when:

- feed turbidity is high
- suspended solids are high
- recovery rate is high
- crossflow velocity is low
- abnormal rapid-fouling or permeability-decline events occur

Cleaning reduces fouling but does not always fully restore baseline permeability. This reflects the difference between reversible fouling and irreversible ageing.

## 5. Feature Engineering

`src/feature_engineering.py` prepares the model-ready dataset.

The pipeline:

1. loads `data/raw/synthetic_membrane_process_data.csv`
2. sorts rows chronologically
3. extracts time features
4. creates 6-hour and 24-hour rolling averages
5. creates 1-hour, 6-hour and 24-hour lag features
6. creates engineering ratios and interactions
7. one-hot encodes categorical variables
8. keeps numerical model features
9. handles missing values from rolling and lag operations
10. saves `data/processed/model_ready_membrane_data.csv`

Rolling and lag features are important because membrane condition is history-dependent.

## 6. Supervised Models

The project trains three modelling tasks:

| Script | Target | Purpose |
|---|---|---|
| `src/train_flux_model.py` | `membrane_flux_lmh` | Productivity monitoring |
| `src/train_permeability_model.py` | `normalised_permeability_pct` | Fouling and cleaning decisions |
| `src/train_quality_model.py` | `permeate_contaminant_mg_l`, `permeate_quality_pass` | Separation performance monitoring |

Models include:

- Linear Regression or Logistic Regression
- Random Forest
- Gradient Boosting

The scripts use a time-based train/test split to mimic real operational forecasting, where future data should not leak into training.

## 7. Anomaly Detection

`src/anomaly_detection.py` trains an Isolation Forest model using process variables such as:

- flux
- TMP
- permeability
- fouling index
- turbidity
- suspended solids
- specific energy
- rejection rate
- selectivity
- recovery

The anomaly detector is compared against the synthetic `anomaly_flag` column using precision, recall, F1-score and a confusion matrix.

Charts are saved in `reports/figures/` to support visual diagnosis.

## 8. Optimisation

`src/optimisation.py` recommends operating conditions that reduce operating cost while protecting process performance.

Decision variables:

- pump speed
- crossflow velocity
- recovery rate
- cleaning frequency

Constraints:

- predicted flux must stay above the minimum
- predicted TMP must stay below the maximum
- predicted normalised permeability must stay above the minimum
- predicted permeate contaminant concentration must stay below the quality limit
- recovery must remain within realistic bounds

This turns the digital twin from monitoring into decision support.

## 9. Dashboard

The Streamlit dashboard in `app/` has six pages:

1. Membrane System Overview
2. Live Monitoring
3. Fouling and Cleaning
4. Separation Performance
5. Anomaly Detection
6. Optimisation

The dashboard is designed for both technical interviewers and non-specialist recruiters. It shows key metrics, time-series charts, event markers, quality comparisons and optimisation recommendations.

## 10. Validation

The project is checked through:

- unit tests in `tests/`
- reproducible `python main.py` rebuild
- saved model performance summary
- generated anomaly figures
- manual dashboard inspection

The current test suite verifies important simulation and optimisation behaviours. A real industrial version would require calibration with plant data, sensor validation, process safety review and uncertainty quantification.

## 11. Limitations

This is a digital twin prototype, not a certified industrial model.

Important limitations:

- the data is synthetic
- model accuracy does not prove real-world performance
- fouling mechanisms are simplified
- quality behaviour is represented by surrogate assumptions
- the optimiser is advisory and not a plant-control system
- real deployment would require expert engineering review

These limitations are intentional and clearly stated to keep the portfolio project honest.
