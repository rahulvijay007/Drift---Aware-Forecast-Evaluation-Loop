import pandas as pd

from drift_eval.config.constants import TARGET_COL


def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly MW data to daily resolution.

    Returns columns: MW_mean, MW_min, MW_max, MW_sum.
    """
    agg = df[[TARGET_COL]].resample("D").agg(
        MW_mean=(TARGET_COL, "mean"),
        MW_min=(TARGET_COL, "min"),
        MW_max=(TARGET_COL, "max"),
        MW_sum=(TARGET_COL, "sum"),
    )
    return agg.dropna()


def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly MW data to weekly resolution (Monday anchor).

    Returns columns: MW_mean, MW_min, MW_max, MW_sum.
    """
    agg = df[[TARGET_COL]].resample("W-MON").agg(
        MW_mean=(TARGET_COL, "mean"),
        MW_min=(TARGET_COL, "min"),
        MW_max=(TARGET_COL, "max"),
        MW_sum=(TARGET_COL, "sum"),
    )
    return agg.dropna()
