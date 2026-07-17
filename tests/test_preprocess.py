import pandas as pd
import pytest

from src.preprocess import chronological_split


def test_chronological_split_has_no_time_overlap():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100, freq="10min")})
    split = chronological_split(frame)
    assert len(split.train) == 70
    assert len(split.validation) == 15
    assert len(split.test) == 15
    assert split.train["date"].max() < split.validation["date"].min() < split.test["date"].min()


def test_invalid_split_fractions_are_rejected():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10, freq="10min")})
    with pytest.raises(ValueError, match="leave a test period"):
        chronological_split(frame, 0.9, 0.1)
