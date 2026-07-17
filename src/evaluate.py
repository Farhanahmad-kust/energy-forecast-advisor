"""Evaluate held-out forecasts and generate metadata, figures, and model card."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import FULL_FEATURES, TARGET_COLUMN, build_manual_features
from src.preprocess import MODEL_RAW_COLUMNS, data_quality_summary
from src.train import seasonal_baseline_predict


def metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denominator = np.abs(y_true) + np.abs(y_pred)
    smape = np.mean(np.divide(2 * np.abs(y_pred - y_true), denominator, out=np.zeros_like(denominator), where=denominator != 0)) * 100
    return {
        "mae_wh": float(mean_absolute_error(y_true, y_pred)),
        "rmse_wh": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r_squared": float(r2_score(y_true, y_pred)),
        "smape_percent": float(smape),
    }


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slices(test: pd.DataFrame, prediction: np.ndarray) -> dict:
    work = test[["date", TARGET_COLUMN]].copy()
    work["prediction"] = prediction
    work["abs_error"] = (work[TARGET_COLUMN] - work["prediction"]).abs()
    work["hour"] = work["date"].dt.hour
    work["weekday"] = work["date"].dt.day_name()
    work["consumption_band"] = pd.cut(work[TARGET_COLUMN], [-np.inf, 50, 100, 200, np.inf], labels=["<=50", "51-100", "101-200", ">200"])
    return {
        "by_hour": {str(k): float(v) for k, v in work.groupby("hour")["abs_error"].mean().items()},
        "by_weekday": {str(k): float(v) for k, v in work.groupby("weekday")["abs_error"].mean().items()},
        "by_consumption_band": {str(k): float(v) for k, v in work.groupby("consumption_band", observed=True)["abs_error"].mean().items()},
    }


def _figures(test: pd.DataFrame, prediction: np.ndarray, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    residual = test[TARGET_COLUMN].to_numpy() - prediction
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(prediction, residual, s=9, alpha=0.25, color="#1f6f78")
    axes[0].axhline(0, color="#d95d39", linewidth=1)
    axes[0].set(title="Held-out residuals", xlabel="Forecast (Wh)", ylabel="Observed - forecast (Wh)")
    axes[1].hist(residual, bins=50, color="#1f6f78", alpha=0.85)
    axes[1].set(title="Residual distribution", xlabel="Residual (Wh)", ylabel="Intervals")
    fig.tight_layout()
    fig.savefig(figure_dir / "residuals.png", dpi=150)
    plt.close(fig)

    sample = test.tail(7 * 144)
    sample_pred = prediction[-len(sample):]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(sample["date"], sample[TARGET_COLUMN], label="Observed", linewidth=1.1, color="#263238")
    ax.plot(sample["date"], sample_pred, label="Forecast", linewidth=1.1, color="#d95d39")
    ax.set(title="Final seven days: next-interval appliance energy", ylabel="Wh")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_dir / "forecast_last_7_days.png", dpi=150)
    plt.close(fig)


def evaluate(raw_path: Path, model_path: Path, context_path: Path, report_dir: Path, processed_dir: Path) -> dict:
    bundle = joblib.load(model_path)
    context = joblib.load(context_path)
    raw, featured, splits, test = context["raw"], context["featured"], context["splits"], context["test"]
    y_test = test[TARGET_COLUMN].to_numpy()

    started = time.perf_counter()
    model_pred = np.clip(bundle["full_model"].predict(test[FULL_FEATURES]), 0, None)
    latency_ms = (time.perf_counter() - started) * 1000 / len(test)
    manual_pred = np.clip(bundle["manual_model"].predict(build_manual_features(test)), 0, None)
    last_observed = test["Appliances"].to_numpy()
    same_interval = featured["Appliances"].shift(143).loc[test.index].to_numpy()
    seasonal = seasonal_baseline_predict(test, bundle["seasonal_baseline"], bundle["seasonal_fallback"])
    comparisons = {
        "last_observed": metrics(y_test, last_observed),
        "same_interval_previous_day": metrics(y_test, same_interval),
        "training_only_weekday_slot_average": metrics(y_test, seasonal),
        "hist_gradient_boosting_full": metrics(y_test, model_pred),
        "hist_gradient_boosting_manual_reduced": metrics(y_test, manual_pred),
    }

    lower = np.clip(model_pred + bundle["uncertainty"]["lower_residual_q05_wh"], 0, None)
    upper = np.clip(model_pred + bundle["uncertainty"]["upper_residual_q95_wh"], 0, None)
    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))
    peak_cut = float(np.quantile(y_test, 0.90))
    peak_mask = y_test >= peak_cut

    chunks = np.array_split(np.arange(len(test)), 3)
    walk_forward = []
    test_start = int(test.index.min())
    for number, positions in enumerate(chunks, 1):
        global_start = test_start + int(positions[0])
        history = featured.iloc[:global_start]
        fold = test.iloc[positions]
        fold_model = clone(bundle["full_model"]).fit(history[FULL_FEATURES], history[TARGET_COLUMN])
        fold_pred = np.clip(fold_model.predict(fold[FULL_FEATURES]), 0, None)
        walk_forward.append({
            "window": number, "start": str(fold["date"].min()), "end": str(fold["date"].max()),
            **metrics(fold[TARGET_COLUMN], fold_pred),
        })

    quality = data_quality_summary(raw)
    results = {
        "data_quality": quality,
        "metrics": comparisons,
        "manual_mae_degradation_percent": float((comparisons["hist_gradient_boosting_manual_reduced"]["mae_wh"] / comparisons["hist_gradient_boosting_full"]["mae_wh"] - 1) * 100),
        "prediction_interval": {"nominal_coverage": 0.90, "test_coverage": coverage, "mean_width_wh": float(np.mean(upper - lower))},
        "peak_demand": {"top_decile_cutoff_wh": peak_cut, "mae_wh": float(mean_absolute_error(y_test[peak_mask], model_pred[peak_mask])), "intervals": int(peak_mask.sum())},
        "error_slices": _slices(test, model_pred),
        "walk_forward_stability": walk_forward,
        "operational": {"mean_inference_latency_ms_per_row": latency_ms, "artifact_size_bytes": int(model_path.stat().st_size)},
        "tuning": context["tuning"],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    _figures(test, model_pred, report_dir / "figures")
    (report_dir / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    full = comparisons["hist_gradient_boosting_full"]
    best_baseline_name, best_baseline = min(
        ((k, v) for k, v in comparisons.items() if not k.startswith("hist_")), key=lambda x: x[1]["mae_wh"]
    )
    report = f"""# Model evaluation

The held-out period is **{splits.dates['test_start']} to {splits.dates['test_end']}**. The full model achieved **{full['mae_wh']:.2f} Wh MAE** and **{full['rmse_wh']:.2f} Wh RMSE**. The strongest baseline was `{best_baseline_name}` at **{best_baseline['mae_wh']:.2f} Wh MAE**.

| Method | MAE (Wh) | RMSE (Wh) | R² | sMAPE |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {name} | {value['mae_wh']:.2f} | {value['rmse_wh']:.2f} | {value['r_squared']:.3f} | {value['smape_percent']:.1f}% |"
        for name, value in comparisons.items()
    ) + f"""

The empirical 90% interval covered **{coverage * 100:.1f}%** of test observations. Peak-demand MAE (top consumption decile, at least {peak_cut:.0f} Wh) was **{results['peak_demand']['mae_wh']:.2f} Wh**. The reduced manual model's MAE changed by **{results['manual_mae_degradation_percent']:.1f}%** relative to the full sequence model.

Anomaly indicators use validation-only positive-residual thresholds conditional on forecast tercile. They identify unexpectedly high observations, not faulty appliances.

See `evaluation.json` for data quality, hour/weekday/consumption slices, tuning trials, chronological walk-forward windows, uncertainty, latency, and model size.
"""
    (report_dir / "MODEL_EVALUATION.md").write_text(report, encoding="utf-8")

    limitations = [
        "Training data comes from one sensor-equipped house, so results do not generalize to all buildings.",
        "The source covers about 4.5 months (January-May 2016), limiting seasonal coverage.",
        "Batch predictions require compatible sensor names, units, and ten-minute timing.",
        "Weather inputs must be available and comparable to the source measurements.",
        "Concept drift from occupants, appliances, tariffs, weather, or sensors requires monitoring and retraining.",
        "Anomaly indicators are residual-based operational signals, not proof of an equipment fault.",
    ]
    metadata = {
        "model_version": bundle["model_version"],
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": {"name": "UCI Appliances Energy Prediction", "dataset_id": 374, "doi": "10.24432/C5VC8G", "csv_sha256": _hash(raw_path)},
        "forecast_horizon": "next 10-minute interval",
        "target": "Appliances energy use (Wh)",
        "split_dates": splits.dates,
        "feature_timing": "Target is shifted -1 after timestamp sorting; lags are positive shifts; all rolling features aggregate Appliances.shift(1).",
        "full_features": bundle["full_features"], "manual_features": bundle["manual_features"],
        "selected_parameters": context["selected_params"],
        "metrics": comparisons, "prediction_interval": results["prediction_interval"],
        "anomaly_configuration": bundle["anomaly"], "manual_anomaly_configuration": bundle["manual_anomaly"],
        "inference_latency_ms_per_row": latency_ms, "artifact_size_bytes": int(model_path.stat().st_size),
        "limitations": limitations,
    }
    (model_path.parent / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw.tail(200)[MODEL_RAW_COLUMNS].to_csv(processed_dir / "batch_example.csv", index=False)
    (processed_dir / "expected_upload_schema.json").write_text(json.dumps({
        "required_columns": MODEL_RAW_COLUMNS,
        "timestamp_format": "parseable date/time; canonical source uses YYYY-MM-DD HH:MM:SS",
        "row_order": "Rows are sorted by timestamp before scoring; one row per 10-minute interval.",
        "history_note": "At least 145 consecutive rows is recommended so daily lag features are populated.",
    }, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/energydata_complete.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/energy_forecaster.joblib"))
    parser.add_argument("--context", type=Path, default=Path("data/processed/training_context.joblib"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    results = evaluate(args.raw, args.model, args.context, args.reports, args.processed)
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
