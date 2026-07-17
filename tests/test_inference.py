from pathlib import Path

import pandas as pd
import pytest

from src.inference import InputValidationError, load_bundle, predict_batch, predict_manual, validate_batch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(ROOT / "models" / "energy_forecaster.joblib")


def test_manual_prediction_has_cost_interval_and_optional_indicator(bundle):
    values = {
        "date": "2026-07-17 12:00:00", "Appliances": 60, "T1": 21.5,
        "RH_1": 40, "T2": 20.2, "RH_2": 41, "T_out": 12, "RH_out": 70,
    }
    result = predict_manual(values, tariff_per_kwh=0.30, observed_next_wh=500, bundle=bundle)
    assert result["prediction_wh"] >= 0
    assert result["lower_wh"] <= result["prediction_wh"] <= result["upper_wh"]
    assert result["estimated_cost"] == pytest.approx(result["prediction_wh"] / 1000 * 0.30)
    assert result["high_use_indicator"] is True


def test_batch_example_scores_and_last_observation_is_unknown(bundle):
    frame = pd.read_csv(ROOT / "data" / "processed" / "batch_example.csv")
    result = predict_batch(frame, tariff_per_kwh=0.25, bundle=bundle)
    assert len(result) == len(frame)
    assert result["prediction_wh"].ge(0).all()
    assert pd.isna(result.iloc[-1]["high_use_indicator"])


def test_batch_schema_error_is_actionable():
    with pytest.raises(InputValidationError, match="missing required columns"):
        validate_batch(pd.DataFrame({"date": ["2024-01-01"], "Appliances": [50]}))


def test_batch_duplicate_timestamp_rejected():
    frame = pd.read_csv(ROOT / "data" / "processed" / "batch_example.csv").head(2)
    frame.loc[1, "date"] = frame.loc[0, "date"]
    with pytest.raises(InputValidationError, match="duplicate timestamps"):
        validate_batch(frame)
