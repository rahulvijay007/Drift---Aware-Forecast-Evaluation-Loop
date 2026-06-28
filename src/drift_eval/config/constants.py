"""Compile-time constants — not user-configurable."""

DATETIME_COL = "Datetime"
TARGET_COL = "MW"

# PSI severity thresholds
PSI_GREEN = 0.1
PSI_YELLOW = 0.2

# Labels mapped from (PSI_GREEN, PSI_YELLOW) boundaries
PSI_RED = PSI_YELLOW  # alias for clarity in comparisons

PSI_LABEL_GREEN = "GREEN"
PSI_LABEL_YELLOW = "YELLOW"
PSI_LABEL_RED = "RED"

# Lag steps in hours (for hourly data)
LAG_STEPS = [1, 24, 48, 168]

# Cyclical encoding periods
HOUR_PERIOD = 24
DOW_PERIOD = 7
MONTH_PERIOD = 12

# Rolling window lengths in hours
ROLLING_MEAN_HOURS = 168   # 7 days
ROLLING_STD_HOURS = 720    # 30 days

# Minimum observations needed before features are valid (= largest lag)
MIN_WARMUP_STEPS = 720  # 30 days, covers rolling_std window

# Feature group names (for documentation and PSI grouping)
FEATURE_GROUPS = {
    "target": [TARGET_COL],
    "lags": [f"{TARGET_COL}_lag_{s}" for s in LAG_STEPS],
    "rolling": [f"{TARGET_COL}_rolling_mean_7d", f"{TARGET_COL}_rolling_std_30d"],
    "cyclical": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "calendar": ["is_holiday"],
}

# Gap classification labels
GAP_SHORT = "SHORT"
GAP_LONG = "LONG"

# MLflow tag keys
MLFLOW_TAG_EVAL_WEEK = "evaluation_week"
MLFLOW_TAG_RETRAIN = "retraining_recommended"
MLFLOW_TAG_ARCH = "architecture"
