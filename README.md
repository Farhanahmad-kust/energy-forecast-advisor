# Smart Energy Forecast and Anomaly Advisor

WattWise is a deployment-ready Streamlit prototype that forecasts appliance energy use for the next 10-minute interval. It supports a reduced-input manual form and full-schema CSV sequences, converts forecasts to estimated tariff cost, provides empirical uncertainty, and marks observations that are unusually high relative to validation residuals.

> Scope: this is a prototype for sensor-equipped buildings similar to the single source house. A high-use indicator is not proof of an appliance fault.
<img width="1917" height="911" alt="image" src="https://github.com/user-attachments/assets/ad00558c-ead8-44ec-97d4-2b4fdcec68fb" />


## Results

The split is chronological: 70% train, 15% validation, and 15% held-out test. The test period runs from 7 May through 27 May 2016.

| Method | MAE (Wh) | RMSE (Wh) | R² | sMAPE |
|---|---:|---:|---:|---:|
| Last observed value | 26.74 | 66.84 | 0.459 | 19.7% |
| Same interval previous day | 52.49 | 109.47 | -0.451 | 37.1% |
| Training-only weekday/slot mean | 49.79 | 89.20 | 0.036 | 39.2% |
| Full HistGradientBoosting | **22.50** | **59.22** | **0.575** | **16.9%** |
| Reduced manual HistGradientBoosting | 23.87 | 61.85 | 0.537 | 18.2% |

The full model improves MAE by 15.9% versus the strongest baseline. Its empirical 90% interval covers 90.2% of held-out observations. Peak-demand error is materially higher (123.41 Wh MAE in the top consumption decile), which is shown as a limitation rather than hidden.

Detailed slices, walk-forward windows, tuning results, source checks, uncertainty, and performance are in [reports/MODEL_EVALUATION.md](reports/MODEL_EVALUATION.md) and [reports/evaluation.json](reports/evaluation.json).
Streanmlit app link to test it .WattWise | Energy Forecast Advisor · Streamlit https://share.google/Nsh494Y4CKlOUr4wM

## Data

The source is the [UCI Appliances Energy Prediction dataset (ID 374)](https://doi.org/10.24432/C5VC8G), collected at ten-minute intervals from one house over about 4.5 months. Raw inputs live in `data/raw/` and are never edited. Archive/CSV sizes and SHA-256 hashes are recorded in [data/raw/SOURCE.md](data/raw/SOURCE.md).

Verify the included files or reproduce the download:

```powershell
python -m src.download_data
```

## Methodology

- Timestamps are parsed and sorted before all feature work; duplicates and missing ten-minute intervals are audited.
- `rv1` and `rv2` are dropped because the dataset authors describe them as random variables.
- The target is shifted to the next interval before chronological splitting.
- The full model uses calendar, current sensor/weather, positive appliance lags, and rolling features calculated from `Appliances.shift(1)`.
- Hyperparameters are selected by validation MAE. The final artifact is refit on train plus validation only, then tested once.
- Manual mode uses current appliance energy, two indoor temperature/humidity pairs, outdoor temperature/humidity, and calendar features. Its 6.1% MAE degradation versus the full model was validated.
- Prediction bounds are the 5th/95th percentiles of validation residuals. High-use thresholds are validation-only 95th-percentile positive residuals conditional on forecast tercile.
- The app loads serialized artifacts and never retrains.

## Local setup

Python 3.11–3.14 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m src.download_data
python -m src.train
python -m src.evaluate
pytest -q
streamlit run app.py
```

The app opens at `http://localhost:8501`. Batch users can download the included example in the UI; 145 or more consecutive rows are recommended so daily lag features are populated.

## Project structure

```text
app.py                         Streamlit manual, batch, and model-facts UI
src/download_data.py           UCI download and SHA-256 verification
src/preprocess.py              Schema cleaning, quality checks, time splits
src/features.py                Leakage-safe full and manual features
src/train.py                   Baselines, tuning, thresholds, serialization
src/evaluate.py                Metrics, slices, figures, stability, metadata
src/inference.py               Manual/batch validation and artifact inference
models/                        Deployable model and metadata
data/processed/                Upload example, schema, held-out artifacts
reports/                       Evaluation report, JSON, and figures
tests/                         Leakage, validation, inference, and app tests
```

## Deploy to Streamlit Community Cloud

1. Push this project, including `models/energy_forecaster.joblib`, to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the main file path to `03_energy_forecast_advisor/app.py` if this folder remains inside the multi-project repository, or `app.py` if it becomes the repository root.
4. Use Python 3.12 or 3.13 and deploy. No secrets, external API, or network data connection are required.

The runtime dependencies are in `requirements.txt`; training-only plotting and testing dependencies are in `requirements-dev.txt`.

## Limitations

- Training covers one house and does not establish generalization to other occupants, buildings, or appliance mixes.
- The 4.5-month collection window lacks full annual seasonality.
- Batch input requires compatible sensors, names, units, weather measurements, and ten-minute timing.
- Predictions depend on available weather fields and source-like sensor calibration.
- Peak consumption is harder to predict than typical demand.
- Occupancy, appliance, tariff, weather, and sensor drift can degrade performance; monitor residuals and retrain with newer representative data.
- Residual-based high-use indicators support operational review only and do not diagnose equipment faults.

## Licence and attribution

Dataset licence: CC BY 4.0. See [data/raw/SOURCE.md](data/raw/SOURCE.md) for exact provenance and hashes. Project code is provided for educational/prototype use.
