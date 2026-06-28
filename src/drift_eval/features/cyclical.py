import numpy as np
import pandas as pd

from drift_eval.config.constants import DOW_PERIOD, HOUR_PERIOD, MONTH_PERIOD


def _sin_cos(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour-of-day, day-of-week, and month-of-year as sin/cos pairs.

    Cyclical encoding ensures numerical proximity at period boundaries
    (e.g., hour 23 and hour 0 are adjacent in the encoded space).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex")

    df = df.copy()

    df["hour_sin"], df["hour_cos"] = _sin_cos(df.index.hour.to_numpy(), HOUR_PERIOD)
    df["dow_sin"], df["dow_cos"] = _sin_cos(df.index.dayofweek.to_numpy(), DOW_PERIOD)
    df["month_sin"], df["month_cos"] = _sin_cos(df.index.month.to_numpy(), MONTH_PERIOD)

    return df
