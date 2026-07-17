# Model evaluation

The held-out period is **2016-05-07 04:30:00 to 2016-05-27 17:50:00**. The full model achieved **22.50 Wh MAE** and **59.22 Wh RMSE**. The strongest baseline was `last_observed` at **26.74 Wh MAE**.

| Method | MAE (Wh) | RMSE (Wh) | R² | sMAPE |
|---|---:|---:|---:|---:|
| last_observed | 26.74 | 66.84 | 0.459 | 19.7% |
| same_interval_previous_day | 52.49 | 109.47 | -0.451 | 37.1% |
| training_only_weekday_slot_average | 49.79 | 89.20 | 0.036 | 39.2% |
| hist_gradient_boosting_full | 22.50 | 59.22 | 0.575 | 16.9% |
| hist_gradient_boosting_manual_reduced | 23.87 | 61.85 | 0.537 | 18.2% |

The empirical 90% interval covered **90.2%** of test observations. Peak-demand MAE (top consumption decile, at least 160 Wh) was **123.41 Wh**. The reduced manual model's MAE changed by **6.1%** relative to the full sequence model.

Anomaly indicators use validation-only positive-residual thresholds conditional on forecast tercile. They identify unexpectedly high observations, not faulty appliances.

See `evaluation.json` for data quality, hour/weekday/consumption slices, tuning trials, chronological walk-forward windows, uncertainty, latency, and model size.
