import pandas as pd

from drift_eval.config.constants import LAG_STEPS, TARGET_COL


def add_lag_features(
    df: pd.DataFrame,
    lags: list[int] | None = None,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Add lag features for the target column.

    Creates columns ``{target_col}_lag_{n}`` for each n in lags.
    NaN rows introduced at series start are left for dropna() in the pipeline.
    """
    if lags is None:
        lags = LAG_STEPS

    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

    return df
