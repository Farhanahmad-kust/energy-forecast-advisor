"""Train baselines and artifact-backed full/manual forecasting models."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from src.features import FULL_FEATURES, MANUAL_FEATURES, TARGET_COLUMN, build_features, build_manual_features
from src.preprocess import chronological_split, load_raw

MODEL_VERSION = "1.0.0"


def _model(**overrides) -> HistGradientBoostingRegressor:
    params = dict(
        loss="absolute_error", learning_rate=0.05, max_iter=300, max_leaf_nodes=25,
        l2_regularization=1.0, min_samples_leaf=20, random_state=42,
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(**params)


def seasonal_baseline_fit(train: pd.DataFrame) -> dict[str, float]:
    """Fit a weekday + ten-minute-slot average using training rows only."""
    keys = train["date"].dt.dayofweek.astype(str) + "_" + (
        train["date"].dt.hour * 6 + train["date"].dt.minute // 10
    ).astype(str)
    values = train.groupby(keys, observed=True)[TARGET_COLUMN].mean()
    return {str(k): float(v) for k, v in values.items()}


def seasonal_baseline_predict(frame: pd.DataFrame, mapping: dict[str, float], fallback: float) -> np.ndarray:
    keys = frame["date"].dt.dayofweek.astype(str) + "_" + (
        frame["date"].dt.hour * 6 + frame["date"].dt.minute // 10
    ).astype(str)
    return keys.map(mapping).fillna(fallback).to_numpy(dtype=float)


def select_model(x_train: pd.DataFrame, y_train: pd.Series, x_val: pd.DataFrame, y_val: pd.Series):
    candidates = [
        {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 25, "l2_regularization": 1.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 40, "l2_regularization": 1.0},
    ]
    results = []
    best = None
    for params in candidates:
        candidate = _model(**params).fit(x_train, y_train)
        mae = mean_absolute_error(y_val, candidate.predict(x_val))
        results.append({**params, "validation_mae": float(mae)})
        if best is None or mae < best[0]:
            best = (mae, params)
    return best[1], results


def conditional_thresholds(predictions: np.ndarray, residuals: np.ndarray) -> dict:
    """Fit high-use thresholds by forecast scale using validation only."""
    edges = np.unique(np.quantile(predictions, [0, 1 / 3, 2 / 3, 1]))
    if len(edges) < 4:
        edges = np.array([-np.inf, np.median(predictions), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    bins = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (predictions >= low) & (predictions < high)
        sample = residuals[mask]
        threshold = np.quantile(sample, 0.95) if len(sample) >= 30 else np.quantile(residuals, 0.95)
        bins.append({"min_forecast": float(low), "max_forecast": float(high), "positive_residual_q95_wh": float(max(0, threshold))})
    return {"method": "validation positive residual 95th percentile by forecast tercile", "bins": bins}


def train(raw_path: Path, model_dir: Path, processed_dir: Path) -> dict:
    raw = load_raw(raw_path)
    featured = build_features(raw, include_target=True).dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    splits = chronological_split(featured)
    train_df, val_df, test_df = splits.train, splits.validation, splits.test
    params, tuning = select_model(
        train_df[FULL_FEATURES], train_df[TARGET_COLUMN], val_df[FULL_FEATURES], val_df[TARGET_COLUMN]
    )
    full_validation_model = _model(**params).fit(train_df[FULL_FEATURES], train_df[TARGET_COLUMN])
    val_pred = np.clip(full_validation_model.predict(val_df[FULL_FEATURES]), 0, None)

    manual_train = build_manual_features(train_df)
    manual_val = build_manual_features(val_df)
    manual_validation_model = _model(**params).fit(manual_train, train_df[TARGET_COLUMN])
    manual_val_pred = np.clip(manual_validation_model.predict(manual_val), 0, None)

    val_residual = val_df[TARGET_COLUMN].to_numpy() - val_pred
    manual_residual = val_df[TARGET_COLUMN].to_numpy() - manual_val_pred
    uncertainty = {
        "method": "empirical validation residual quantiles",
        "lower_residual_q05_wh": float(np.quantile(val_residual, 0.05)),
        "upper_residual_q95_wh": float(np.quantile(val_residual, 0.95)),
    }
    manual_uncertainty = {
        "method": "empirical validation residual quantiles",
        "lower_residual_q05_wh": float(np.quantile(manual_residual, 0.05)),
        "upper_residual_q95_wh": float(np.quantile(manual_residual, 0.95)),
    }
    anomaly = conditional_thresholds(val_pred, val_residual)
    manual_anomaly = conditional_thresholds(manual_val_pred, manual_residual)

    combined = pd.concat([train_df, val_df], ignore_index=True)
    full_model = _model(**params).fit(combined[FULL_FEATURES], combined[TARGET_COLUMN])
    manual_model = _model(**params).fit(build_manual_features(combined), combined[TARGET_COLUMN])
    seasonal = seasonal_baseline_fit(train_df)
    fallback = float(train_df[TARGET_COLUMN].mean())

    bundle = {
        "model_version": MODEL_VERSION,
        "full_model": full_model,
        "manual_model": manual_model,
        "full_features": FULL_FEATURES,
        "manual_features": MANUAL_FEATURES,
        "uncertainty": uncertainty,
        "manual_uncertainty": manual_uncertainty,
        "anomaly": anomaly,
        "manual_anomaly": manual_anomaly,
        "seasonal_baseline": seasonal,
        "seasonal_fallback": fallback,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "energy_forecaster.joblib", compress=3)
    test_df.to_csv(processed_dir / "test_features.csv", index=False)
    val_df[["date", TARGET_COLUMN]].assign(prediction_wh=val_pred).to_csv(
        processed_dir / "validation_predictions.csv", index=False
    )
    context = {
        "raw": raw, "featured": featured, "splits": splits, "test": test_df,
        "validation_predictions": val_pred, "manual_validation_predictions": manual_val_pred,
        "tuning": tuning, "selected_params": params,
    }
    joblib.dump(context, processed_dir / "training_context.joblib", compress=3)
    return context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/energydata_complete.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    started = time.perf_counter()
    context = train(args.raw, args.models, args.processed)
    print(json.dumps({"selected_params": context["selected_params"], "seconds": round(time.perf_counter() - started, 2)}, indent=2))


if __name__ == "__main__":
    main()
