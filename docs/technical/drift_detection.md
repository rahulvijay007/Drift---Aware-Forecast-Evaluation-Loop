# Drift Detection

## Overview

Two types of monitoring run on a schedule:

| Schedule | Check | Trigger |
|---|---|---|
| Daily | PSI per input feature vs training baseline | Feature PSI ≥ 0.2 → flag feature RED |
| Weekly | RMSE / MAE / MAPE on recent actuals vs predictions | MAPE rising 3+ consecutive weeks → tag `retraining_recommended=True` in MLflow |

## Population Stability Index (PSI)

PSI measures how much a distribution has shifted relative to a reference:

```
PSI = Σ (actual_pct_i - expected_pct_i) × ln(actual_pct_i / expected_pct_i)
```

Where `actual_pct_i` and `expected_pct_i` are the fraction of observations in bin *i* for the current and training distributions respectively.

### Binning Strategy

Bins are defined by the **quantiles of the training distribution** (10 deciles by default), not equal-width bins. This matters because:

- Energy MW data is right-skewed (rare high-demand peaks)
- Equal-width bins concentrate ~80% of observations in the lower bins, producing near-zero expected counts in high-MW bins
- Any shift in the upper tail would produce unstable PSI (log of near-zero fractions)

Quantile bins guarantee each bin has equal expected count from the training distribution, making PSI values comparable across different features.

### Floor Value

Each bin fraction is floored at `1e-4` to prevent `log(0)`. This has negligible effect on real distributions (the true fraction is rarely below `1e-4` for 10,000+ point windows).

### Thresholds

| PSI Range | Label | Meaning |
|---|---|---|
| `< 0.10` | GREEN | No meaningful distribution shift |
| `0.10 – 0.20` | YELLOW | Some shift; monitor trend |
| `≥ 0.20` | RED | Significant shift; investigate and consider retraining |

These thresholds are industry-standard (originally from credit risk score monitoring, widely adopted in ML production systems).

### Which Features Are Checked?

All 35 feature columns in `feature_columns.json`. The most informative in practice:
- `MW_lag_168`: Shift here means consumption this week looks different from the same time last week
- `MW_rolling_mean_7d`: Rising or falling average load levels
- `MW_rolling_std_30d`: Changing volatility regime
- Cyclical features (`hour_sin/cos`, etc.) are stable by construction — they only shift if the underlying data frequency changes

### Daily Check Workflow

```python
# scripts/check_drift.py --date 2024-01-15 --mode daily
current_window = df_features[date - 1day : date]
baseline_df = pd.read_parquet("data/baselines/feature_baselines.parquet")

monitor = DriftMonitor(baseline_df, reports_dir="data/baselines/drift_reports/")
report = monitor.daily_check(current_window, date_label="2024-01-15")
# → saves data/baselines/drift_reports/2024-01-15.json
# → report.overall_status = "GREEN" | "YELLOW" | "RED"
# → report.flagged_features = ["MW_lag_168", ...] if any PSI ≥ 0.2
```

## OOD Detection (Per-Request)

The serving API also checks each prediction request for **out-of-distribution (OOD) features**. This is different from PSI:

- PSI: population-level, compares the distribution of many recent observations vs training
- OOD: instance-level, checks whether the *current* observation falls outside the training envelope

**Method:** 1st–99th percentile bounds fitted on training data (`data/processed/ood_detector.json`). If any feature of the most recent observation is outside `[q1, q99]`, that feature is flagged `true` in the API response `ood_flags`.

**Interpretation:** OOD flags don't mean the prediction is wrong — but they indicate the model is extrapolating. High OOD flags correlate with higher prediction error.

## MAPE Trend Detection

Every weekly evaluation run computes MAPE and logs it to MLflow. The drift monitor maintains a rolling window of the last 3 weekly MAPE values. If all 3 show a monotonic increase:

```python
WeeklyEvaluator.check_mape_trend([mape_w1, mape_w2, mape_w3])
# → True if mape_w1 < mape_w2 < mape_w3
```

This triggers:
1. A `WARNING` log entry
2. MLflow tag `retraining_recommended=True` on the latest evaluation run
3. The `/metrics` endpoint will surface this tag

A single bad week doesn't trigger the alarm — the filter requires 3 consecutive rising weeks to distinguish a real degradation trend from normal week-to-week variance.
