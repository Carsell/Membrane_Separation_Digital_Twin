# Dashboard Guide

This guide explains how to use the Streamlit dashboard for the Membrane Separation Digital Twin project.

Start the dashboard from the project root:

```bash
streamlit run app/streamlit_app.py
```

The dashboard loads:

```text
data/processed/model_ready_membrane_data.csv
```

If the processed dataset does not exist, run:

```bash
python main.py
```

## Page 1: Membrane System Overview

Use this page for a high-level health check.

Key metrics include:

- membrane flux
- transmembrane pressure
- permeability
- normalised permeability
- fouling index
- recovery rate
- specific energy
- operating cost
- system health score

Recruiter-friendly interpretation:

This page shows that the project is not just a model; it is an operational monitoring product.

Technical interpretation:

Look for divergence between productivity and health. A system can maintain flux while permeability declines if pressure rises. That is a warning sign.

## Page 2: Live Monitoring

Use this page to inspect time-series process behaviour.

Look for:

- rising TMP
- falling permeability
- flux instability
- high feed turbidity
- energy spikes
- abnormal operating states

The scenario inputs let users explore how simple changes in pressure, permeability and pH affect expected process behaviour.

## Page 3: Fouling and Cleaning

Use this page to understand membrane condition.

Important signals:

- fouling index
- normalised permeability
- TMP
- hours since last clean
- CIP events
- cleaning effectiveness
- cleaning chemical dose

How to read it:

- rising fouling plus falling permeability suggests membrane resistance is increasing
- cleaning events should reduce fouling or improve permeability
- weak recovery after cleaning may indicate cleaning failure or irreversible fouling

## Page 4: Separation Performance

Use this page to inspect feed and product quality.

Important signals:

- feed contaminant concentration
- permeate contaminant concentration
- concentrate contaminant concentration
- rejection rate
- selectivity index
- lithium recovery
- permeate quality pass/fail

How to read it:

High flux is not enough if permeate quality fails. This page connects productivity to separation purpose.

## Page 5: Anomaly Detection

Use this page to investigate abnormal behaviour.

Anomaly types include:

- `feed_quality_shock`
- `rapid_fouling`
- `pressure_spike`
- `permeability_decline`
- `cleaning_failure`
- `sensor_drift`
- `pump_instability`
- `selectivity_loss`

How to read it:

An anomaly flag should trigger investigation, not blind acceptance. Compare flux, TMP, permeability, fouling, feed quality and energy to understand the likely cause.

## Page 6: Optimisation

Use this page to test decision-support scenarios.

Inputs include:

- feed flow
- feed temperature
- pH
- conductivity
- turbidity
- suspended solids
- contaminant concentration
- current pump speed
- current crossflow velocity
- current recovery rate
- current fouling index
- current TMP
- current normalised permeability

Outputs include:

- recommended pump speed
- recommended crossflow velocity
- recommended recovery rate
- recommended cleaning frequency
- predicted flux
- predicted TMP
- predicted permeability
- predicted permeate contaminant
- predicted operating cost
- estimated cost and energy savings
- recommended action

How to read it:

The recommendation is constrained. It should reduce cost only while maintaining productivity, membrane health and permeate quality.

## Recommended Screenshots for GitHub

For a strong README, capture:

1. overview page with key metrics
2. fouling and cleaning page showing CIP/backwash events
3. separation performance page showing feed vs permeate quality
4. anomaly detection page showing event timeline
5. optimisation page showing recommended operating conditions

These screenshots communicate the full digital twin workflow quickly.
