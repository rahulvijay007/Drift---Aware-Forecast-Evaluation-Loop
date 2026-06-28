# Data Pipeline

## Dataset

**AEP Hourly Energy Consumption** (PJM North America)
- Source: Kaggle — "Hourly Energy Consumption" by Rob Mulla
- File: `AEP_hourly.csv`
- Coverage: ~2004–2018, 121,273 hourly records
- Column: `Datetime` (US/Eastern, naive), `AEP_MW` (renamed to `MW`)
- Units: Megawatts (MW), grid-scale (range roughly 9,000–26,000 MW)

## Stage 1: Ingestion (`scripts/ingest.py`)

### Loading (`ingestion/loader.py`)
- `load_pjm_csv(path)` → DataFrame with `DatetimeIndex`, `MW` column
- Validates both required columns exist; coerces `MW` to numeric

### UTC Normalisation (`ingestion/normalizer.py`)
PJM data is US/Eastern (UTC-5 in winter, UTC-4 in summer). Two DST edge cases:
- **Spring-forward**: clocks skip from 2:00 → 3:00. The 2:xx timestamps don't exist. `tz_localize(nonexistent="NaT")` marks these as NaT → dropped → gap of 1 hour (SHORT, filled by interpolation).
- **Fall-back**: clocks repeat 1:00–2:00. Creates ambiguous timestamps. `tz_localize(ambiguous="NaT")` marks the duplicate → dropped → gap of 1 hour (SHORT, filled).

### Physical Validation (`ingestion/validator.py`)
- Values outside `[0, 80_000]` MW are removed to `flagged_df`
- AEP region peak ~26,000 MW; global ceiling 80,000 leaves headroom for data errors without false positives
- Gaps detected by reindexing to full hourly frequency and finding NaN runs
- Gap classification: ≤6 hours = SHORT (interpolate), >6 hours = LONG (flag)

### Imputation (`preprocessing/imputer.py`)
- SHORT gaps: `Series.interpolate(method="time")` — linear between adjacent timestamps
- LONG gaps: left as NaN; `MW_long_gap_flag=True` column marks affected rows
- Training data excludes long-gap rows via `dropna()` in the feature pipeline

## Stage 2: Preprocessing (`scripts/preprocess.py`)

### Scaling
- `MinMaxScaler` fit **only on the training split** (first 70% of data) to prevent leakage
- Scales `MW` to `[0, 1]`; scaler saved to `data/processed/scaler.pkl` (joblib)
- All subsequent stages operate on scaled values; predictions are inverse-transformed for metrics

### Resampling
- Daily: `.resample("D").agg(mean, min, max, sum)` → `pjm_daily.parquet`
- Weekly: `.resample("W-MON")` with Monday anchor → `pjm_weekly.parquet`
- Used in notebooks for EDA; not used directly in the training pipeline

## Stage 3: Feature Engineering (`features/pipeline.py`)

### Lag Features (`features/lag_features.py`)
| Column | Source | Notes |
|---|---|---|
| `MW_lag_1` | t−1 | Captures autoregressive persistence |
| `MW_lag_24` | t−24 | Same hour yesterday (diurnal cycle) |
| `MW_lag_48` | t−48 | Same hour 2 days ago |
| `MW_lag_168` | t−168 | Same hour last week (weekly cycle) |

First 168 rows contain NaN for `MW_lag_168` → dropped by `dropna()`.

### Rolling Statistics (`features/rolling_stats.py`)
| Column | Window | Purpose |
|---|---|---|
| `MW_rolling_mean_7d` | 168h | Recent average load level |
| `MW_rolling_std_30d` | 720h | Volatility regime indicator |

`min_periods=1` avoids NaN at series start; early inaccurate values are always dropped anyway (lag warmup is the binding constraint).

### Cyclical Encodings (`features/cyclical.py`)
| Columns | Period | Why cyclical? |
|---|---|---|
| `hour_sin`, `hour_cos` | 24 | Hour 23 and hour 0 are adjacent |
| `dow_sin`, `dow_cos` | 7 | Sunday and Monday are adjacent |
| `month_sin`, `month_cos` | 12 | December and January are adjacent |

Formula: `sin(2π × value / period)`, `cos(2π × value / period)`

### Calendar Features (`features/calendar.py`)
| Column | Source | Notes |
|---|---|---|
| `is_holiday` | `holidays.US()` | US Federal holidays; 0/1 integer |

### Baseline Distributions
The training-split feature array is saved as `data/baselines/feature_baselines.parquet`. This is the reference distribution for PSI drift detection. It is version-controlled (not gitignored) so drift comparisons remain reproducible even after model updates.

## Temporal Split

```
│◄────────── 70% train ──────────►│◄── 15% val ──►│◄── 15% test ──►│
│                                  │               │                 │
Row 0                          Row ~84,890    Row ~103,082     Row ~121,273
(2004-01)                      (2013-10)      (2015-06)        (2018-08)
```

Split is purely temporal — no shuffling. Shuffling time series would leak future information into the training set via lag features.
