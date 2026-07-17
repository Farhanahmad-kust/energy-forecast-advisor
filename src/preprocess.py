"""Load, validate, and chronologically split the UCI energy data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "date", "Appliances", "lights", "T1", "RH_1", "T2", "RH_2", "T3",
    "RH_3", "T4", "RH_4", "T5", "RH_5", "T6", "RH_6", "T7", "RH_7",
    "T8", "RH_8", "T9", "RH_9", "T_out", "Press_mm_hg", "RH_out",
    "Windspeed", "Visibility", "Tdewpoint", "rv1", "rv2",
]
MODEL_RAW_COLUMNS = [c for c in RAW_COLUMNS if c not in {"rv1", "rv2"}]


@dataclass(frozen=True)
class SplitData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def dates(self) -> dict[str, str]:
        return {
            "train_start": str(self.train["date"].min()),
            "train_end": str(self.train["date"].max()),
            "validation_start": str(self.validation["date"].min()),
            "validation_end": str(self.validation["date"].max()),
            "test_start": str(self.test["date"].min()),
            "test_end": str(self.test["date"].max()),
        }


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV without modifying it and enforce its canonical schema."""
    frame = pd.read_csv(path, skipinitialspace=True)
    missing = sorted(set(RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Raw data is missing columns: {', '.join(missing)}")
    frame = frame[RAW_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError(f"Raw data has {int(frame['date'].isna().sum())} invalid timestamps")
    numeric = [c for c in RAW_COLUMNS if c != "date"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    return frame.drop(columns=["rv1", "rv2"])


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> SplitData:
    """Split rows in time order; never shuffle time series observations."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test period")
    ordered = frame.sort_values("date", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= n:
        raise ValueError("Dataset is too small for the requested chronological split")
    return SplitData(
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:validation_end].copy(),
        ordered.iloc[validation_end:].copy(),
    )


def data_quality_summary(frame: pd.DataFrame) -> dict:
    """Return deployment-friendly source quality checks."""
    timestamp = frame["date"]
    expected = pd.date_range(timestamp.min(), timestamp.max(), freq="10min")
    ranges = {
        c: {"min": float(frame[c].min()), "max": float(frame[c].max())}
        for c in frame.columns if c != "date"
    }
    return {
        "rows": int(len(frame)),
        "start": str(timestamp.min()),
        "end": str(timestamp.max()),
        "duplicate_timestamps": int(timestamp.duplicated().sum()),
        "missing_intervals": int(len(expected.difference(pd.DatetimeIndex(timestamp)))),
        "missing_values": {c: int(v) for c, v in frame.isna().sum().items()},
        "sensor_ranges": ranges,
        "target_distribution_wh": {
            k: float(v) for k, v in frame["Appliances"].describe(
                percentiles=[0.5, 0.9, 0.95, 0.99]
            ).items()
        },
    }
