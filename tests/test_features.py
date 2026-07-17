import numpy as np
import pandas as pd

from src.features import TARGET_COLUMN, build_features


def sample_frame(values=(10, 20, 30, 40, 50)):
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=len(values), freq="10min"),
        "Appliances": values,
    })


def test_target_is_next_interval_and_lags_are_past_only():
    result = build_features(sample_frame())
    assert result.loc[0, TARGET_COLUMN] == 20
    assert result.loc[3, TARGET_COLUMN] == 50
    assert np.isnan(result.loc[4, TARGET_COLUMN])
    assert np.isnan(result.loc[0, "appliances_lag_1"])
    assert result.loc[3, "appliances_lag_1"] == 30
    assert result.loc[3, "appliances_lag_2"] == 20


def test_rolling_features_never_use_current_or_future_values():
    original = build_features(sample_frame())
    changed = build_features(sample_frame(values=(10, 20, 9999, 40, 50)))
    # At row 2, the current value changed dramatically, but its past-only rolling feature cannot change.
    assert original.loc[2, "appliances_roll_mean_3"] == changed.loc[2, "appliances_roll_mean_3"]
    assert original.loc[2, "appliances_roll_mean_3"] == 15
    # The changed current value becomes available only to later rows.
    assert changed.loc[3, "appliances_roll_mean_3"] != original.loc[3, "appliances_roll_mean_3"]


def test_sort_happens_before_feature_engineering():
    frame = sample_frame().iloc[::-1].reset_index(drop=True)
    result = build_features(frame)
    assert result["date"].is_monotonic_increasing
    assert result.loc[1, "appliances_lag_1"] == 10
