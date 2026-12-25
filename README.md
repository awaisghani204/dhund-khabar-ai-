# Dhund-Khabar AI

Dhund-Khabar AI is a Python and Streamlit application for exploring and forecasting winter air pollution in Lahore and Peshawar, Pakistan.

The project trains models to forecast PM2.5 and US AQI 24, 48, and 72 hours ahead, compares them with persistence and classical baselines, and presents forecasts, model metrics, EPA-style AQI tiers, and a what-if weather simulation in an interactive dashboard.

> **Disclaimer:** This is a student learning project, not an official health-warning or emergency-alert system.

## Features

- Hourly PM2.5 and US AQI forecasts for Lahore and Peshawar
- 24-, 48-, and 72-hour forecast horizons
- Leakage-safe, time-based train/test evaluation
- Linear Regression, Gradient Boosting, Random Forest, and optional XGBoost support
- Persistence baseline and model-comparison metrics
- Interactive Streamlit dashboard
- What-if simulation for wind, temperature, and humidity
- EPA-style AQI tier mapping and policy advisories
- Automated tests for data processing, models, alerts, and the dashboard data layer

## How It Works

The pipeline uses hourly data from 2022-2026, creates city-specific lag, rolling, weather, and calendar features, and evaluates each horizon on a fixed chronological split starting on January 1, 2025.

The dashboard does not train models. It loads the processed features, saved `.joblib` models, and generated result files.

## Tech Stack

- Python
- Streamlit
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- pytest

## Getting Started

### Requirements

- Python 3.10 or newer
- pip

### Installation

```bash
git clone https://github.com/awaisghani204/dhund-khabar-ai-.git
cd dhund-khabar-ai-
python -m pip install -r requirements.txt
```

### Prepare the data and models

Run these commands from the project root:

```bash
python scripts/audit_data.py
python -m src.pipeline
python scripts/train_all.py
```

Training writes processed datasets, model files, metrics, sensitivity results, and figures to `data/processed/`, `models/`, and `results/`.

### Launch the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit.

## Testing

```bash
python -m pytest
```

To redraw existing figures without retraining:

```bash
python scripts/train_all.py --figures-only
```

## Project Structure

```text
app.py                 Streamlit dashboard
data/                  Raw and processed data
docs/                  Audit and dashboard design documentation
models/                Trained model artifacts
results/               Metrics, sensitivity, logs, and figures
scripts/               Data audit and training entry points
src/                   Pipeline, model, alert, chart, and live-data modules
tests/                 Automated pytest suite
```

## Data and Limitations

The input is an hourly Open-Meteo/CAMS-based air-quality and weather dataset for Lahore and Peshawar. It is model output, not a ground-sensor observation network.

The what-if lab is a statistical scenario explorer: it uses a trained model to estimate how predictions change under adjusted weather inputs. It is not a physical atmospheric simulation and should not be used for medical or emergency decisions.

Additional dataset provenance and audit details are available in [`docs/data_source_check.md`](docs/data_source_check.md) and [`docs/data_audit.md`](docs/data_audit.md).

## License

No license file is currently included. All rights remain with the repository owner unless a license is added.
