import pandas as pd

from drift_eval.config.constants import ROLLING_MEAN_HOURS, ROLLING_STD_HOURS, TARGET_COL


def add_rolling_stats(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    mean_window: int = ROLLING_MEAN_HOURS,
    std_window: int = ROLLING_STD_HOURS,
) -> pd.DataFrame:
    """Add rolling mean (7-day) and rolling std (30-day) of the target.

    min_periods=1 avoids NaN at series start for the rolling computation.
    The lag warmup (168 steps) is the binding constraint, so the slightly
    inaccurate early rolling values are always dropped by the pipeline dropna.
    """
    df = df.copy()
    df[f"{target_col}_rolling_mean_7d"] = (
        df[target_col].rolling(window=mean_window, min_periods=1).mean()
    )
    df[f"{target_col}_rolling_std_30d"] = (
        df[target_col].rolling(window=std_window, min_periods=1).std()
    )
    return df
