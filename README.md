# Membrane Separation Digital Twin

A professional Python portfolio project that prototypes a digital twin for an advanced membrane separation process using physics-informed synthetic data.

The project is inspired by public concepts in advanced membrane filtration, industrial water treatment, desalination and resource recovery. It does **not** use proprietary Evove data, does **not** model Evove's exact technology and does **not** claim to represent any specific commercial membrane product or plant.

## What This Project Does

The project simulates one year of hourly membrane process operation and builds an end-to-end analytics workflow:

- synthetic feed, operating, performance, fouling, cleaning, energy, cost and anomaly data
- model-ready time-series features with rolling averages, lags and engineering ratios
- supervised models for flux, permeability and permeate quality prediction
- Isolation Forest anomaly detection for abnormal operating states
- constrained optimisation for lower-cost operating recommendations
- a six-page Streamlit dashboard for monitoring, diagnosis and decision support
- a dissertation-style PDF report explaining the engineering and data science concepts

## Key Engineering Concepts

- **Feed turbidity:** cloudiness of the incoming feed, measured in NTU. Higher turbidity usually means more fine particles and higher fouling risk.
- **Suspended solids:** particle mass in the feed, measured in mg/L. High solids can form cake layers or block membrane pores.
- **Membrane flux:** permeate production per membrane area, measured in LMH.
- **Permeability:** how easily liquid passes through the membrane for each bar of pressure, measured in LMH/bar.
- **Transmembrane pressure (TMP):** effective pressure driving liquid through the membrane.
- **Recovery rate:** percentage of feed converted into permeate.
- **Fouling index:** synthetic indicator of accumulated membrane fouling.
- **Rejection rate:** percentage of contaminant retained by the membrane.
- **Selectivity index:** synthetic measure of separation preference and advanced separation performance.
- **CIP:** clean-in-place chemical cleaning used when routine backwash is not enough.

## Project Structure

```text
.
├── app/
│   ├── dashboard_utils.py
│   ├── pages/
│   └── streamlit_app.py
├── data/
│   ├── processed/
│   └── raw/
├── docs/
├── models/
├── notebooks/
├── reports/
│   ├── figures/
│   ├── membrane_separation_digital_twin_project_walkthrough.pdf
│   └── model_performance_summary.md
├── src/
│   ├── anomaly_detection.py
│   ├── data_generator.py
│   ├── feature_engineering.py
│   ├── fouling_model.py
│   ├── membrane_simulation.py
│   ├── optimisation.py
│   ├── train_flux_model.py
│   ├── train_permeability_model.py
│   └── train_quality_model.py
└── tests/
```

## Quick Start

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Rebuild the data, features, trained models, anomaly charts and model summary:

```bash
python main.py
```

Run the test suite:

```bash
pytest
```

Launch the Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Main Outputs

- `data/raw/synthetic_membrane_process_data.csv`
- `data/processed/model_ready_membrane_data.csv`
- `models/flux_prediction_model.pkl`
- `models/permeability_model.pkl`
- `models/permeate_quality_model.pkl`
- `models/anomaly_detector.pkl`
- `reports/model_performance_summary.md`
- `reports/figures/*.png`
- `reports/membrane_separation_digital_twin_project_walkthrough.pdf`

## Portfolio Positioning

This project demonstrates data science applied to a physical engineering system. It connects process assumptions, time-series feature engineering, machine learning, anomaly detection, numerical optimisation and dashboard design into one reproducible workflow.

The synthetic dataset is designed for transparent portfolio demonstration. Real industrial deployment would require calibration with plant data, sensor validation, uncertainty analysis, process safety review and domain expert sign-off.
