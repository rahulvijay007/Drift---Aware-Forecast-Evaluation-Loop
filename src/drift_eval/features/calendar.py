import pandas as pd

try:
    import holidays as holidays_lib
    _HOLIDAYS_AVAILABLE = True
except ImportError:
    _HOLIDAYS_AVAILABLE = False


def add_holiday_flag(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    """Add a binary is_holiday column (1 = US Federal holiday, 0 = not).

    If the ``holidays`` package is not installed, fills the column with zeros
    and logs a warning so the pipeline can still run.
    """
    df = df.copy()

    if not _HOLIDAYS_AVAILABLE:
        import warnings
        warnings.warn(
            "holidays package not installed; is_holiday will be all zeros.",
            RuntimeWarning,
            stacklevel=2,
        )
        df["is_holiday"] = 0
        return df

    years = range(df.index.min().year, df.index.max().year + 1)
    us_holidays = getattr(holidays_lib, country)(years=list(years))

    dates = df.index.normalize()
    df["is_holiday"] = dates.map(lambda d: int(d in us_holidays))

    return df
