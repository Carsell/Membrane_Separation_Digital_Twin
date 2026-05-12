# Data Dictionary

This document describes the main datasets used by the Membrane Separation Digital Twin project. The values are synthetic and physics-informed; they are designed for portfolio demonstration and do not represent proprietary plant data or any specific commercial membrane technology.

## Datasets

| File | Description |
|---|---|
| `data/raw/synthetic_membrane_process_data.csv` | Hourly synthetic membrane process data for 365 operating days. |
| `data/processed/model_ready_membrane_data.csv` | Feature-engineered modelling table with time features, rolling averages, lags, derived ratios and encoded categorical variables. |

## Time Columns

| Column | Unit / Type | Meaning |
|---|---:|---|
| `timestamp` | datetime | Hourly timestamp for each simulated observation. |
| `operating_day` | day number | Day of operation from 1 to 365. |
| `hour` | 0-23 | Hour of day. |
| `day_of_week` | 0-6 | Day of week, useful for operating schedule patterns. |
| `month` | 1-12 | Calendar month, useful for seasonal effects. |
| `operating_week` | week number | Engineered week of operation in the processed dataset. |
| `timestamp_unix` | seconds | Numeric timestamp for chronological model splitting. |

## Feed Stream Conditions

| Column | Unit | Meaning |
|---|---:|---|
| `feed_flow_m3h` | m3/h | Incoming feed flow rate to the membrane system. |
| `feed_temperature_c` | deg C | Feed temperature, which affects viscosity and permeability. |
| `feed_ph` | pH | Acidity/alkalinity of the feed. pH drift can affect rejection and selectivity. |
| `feed_conductivity_us_cm` | uS/cm | Electrical conductivity, used as a proxy for dissolved ionic content. |
| `feed_turbidity_ntu` | NTU | Cloudiness of the feed. Higher turbidity usually means higher particle load and fouling risk. |
| `feed_suspended_solids_mg_l` | mg/L | Mass concentration of suspended particles in the feed. |
| `feed_contaminant_mg_l` | mg/L | Synthetic target contaminant concentration in the feed. |
| `feed_lithium_mg_l` | mg/L | Synthetic lithium concentration for resource recovery demonstration. |
| `feed_salinity_mg_l` | mg/L | Dissolved salt concentration, relevant to osmotic pressure and separation challenge. |

## Membrane Operating Conditions

| Column | Unit | Meaning |
|---|---:|---|
| `membrane_area_m2` | m2 | Installed active membrane area. |
| `permeate_flow_m3h` | m3/h | Flow rate passing through the membrane. |
| `concentrate_flow_m3h` | m3/h | Retained stream flow rate leaving the membrane system. |
| `recovery_rate_pct` | percent | Percentage of feed converted into permeate. |
| `membrane_flux_lmh` | L/m2/h | Permeate flow per unit membrane area. Key productivity metric. |
| `crossflow_velocity_ms` | m/s | Feed velocity across the membrane surface. Higher crossflow can reduce fouling but costs energy. |
| `inlet_pressure_bar` | bar | Pressure at membrane inlet. |
| `outlet_pressure_bar` | bar | Pressure at membrane outlet. |
| `transmembrane_pressure_bar` | bar | Effective pressure driving permeate through the membrane. |
| `pump_speed_pct` | percent | Pump operating speed as a percentage of nominal capacity. |

## Membrane Performance

| Column | Unit | Meaning |
|---|---:|---|
| `baseline_permeability_lmh_bar` | LMH/bar | Clean baseline membrane permeability. |
| `permeability_lmh_bar` | LMH/bar | Current effective permeability after fouling, cleaning and temperature effects. |
| `normalised_permeability_pct` | percent | Current permeability as a percentage of clean baseline. Key membrane health indicator. |
| `rejection_rate_pct` | percent | Percentage of contaminant retained by the membrane. |
| `selectivity_index` | index | Synthetic measure of separation preference and advanced separation performance. |
| `permeate_contaminant_mg_l` | mg/L | Contaminant concentration in the permeate stream. |
| `concentrate_contaminant_mg_l` | mg/L | Contaminant concentration in the concentrate stream. |
| `lithium_recovery_pct` | percent | Synthetic recovery of lithium for resource recovery demonstration. |
| `permeate_quality_pass` | boolean | Whether permeate contaminant concentration passes the synthetic quality threshold. |

## Fouling and Cleaning

| Column | Unit / Type | Meaning |
|---|---:|---|
| `fouling_index` | 0-1 index | Synthetic indicator of accumulated membrane fouling. |
| `fouling_rate` | index/hour | Hourly fouling growth rate based on feed quality and operating stress. |
| `hours_since_last_clean` | hours | Time since the previous backwash or CIP event. |
| `backwash_frequency_hr` | hours | Target routine backwash interval. |
| `cip_required` | boolean | Whether operating state indicates chemical cleaning is required. |
| `cip_event` | boolean | Whether a clean-in-place event occurs in that hour. |
| `cleaning_effectiveness_pct` | percent | Estimated performance recovery from cleaning. |
| `cleaning_chemical_dose_mg_l` | mg/L | Chemical dose used during cleaning events. |

## Energy, Cost and Carbon

| Column | Unit | Meaning |
|---|---:|---|
| `specific_energy_kwh_m3` | kWh/m3 | Energy required per cubic metre of permeate. |
| `energy_consumption_kwh` | kWh/h | Hourly electricity consumption. |
| `energy_cost_gbp_hr` | GBP/h | Hourly electricity cost. |
| `chemical_cost_gbp_hr` | GBP/h | Hourly process chemical cost. |
| `cleaning_cost_gbp_hr` | GBP/h | Hourly cost assigned to cleaning events. |
| `operating_cost_gbp_hr` | GBP/h | Combined hourly operating cost. |
| `carbon_intensity_kgco2e_hr` | kgCO2e/h | Hourly carbon impact from energy use. |

## Digital Twin Outputs

| Column | Unit / Type | Meaning |
|---|---:|---|
| `system_health_score` | 0-100 score | Combined health score based on TMP, permeability, fouling, energy and quality. |
| `performance_state` | category | Human-readable operating state: `healthy`, `watch` or `degraded`. |
| `anomaly_flag` | boolean | Whether the row contains a synthetic abnormal event. |
| `anomaly_type` | category | Event label such as `normal`, `feed_quality_shock`, `rapid_fouling`, `pressure_spike`, `permeability_decline`, `cleaning_failure`, `sensor_drift`, `pump_instability` or `selectivity_loss`. |
| `recommended_action` | text | Synthetic digital twin action recommendation. |

## Engineered Modelling Features

The processed dataset adds:

- rolling averages over 6-hour and 24-hour windows
- lag features at 1-hour, 6-hour and 24-hour offsets
- `pressure_flux_ratio`
- `fouling_pressure_interaction`
- `energy_per_m3`
- one-hot encoded `anomaly_type` columns
- one-hot encoded `performance_state` columns

These features help models learn recent process history and engineering interactions instead of relying only on current readings.
