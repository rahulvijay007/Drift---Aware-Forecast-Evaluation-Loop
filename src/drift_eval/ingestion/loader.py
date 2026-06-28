from pathlib import Path

import pandas as pd

from drift_eval.config.constants import DATETIME_COL, TARGET_COL


def load_pjm_csv(path: Path) -> pd.DataFrame:
    """Load a raw PJM hourly CSV file into a DataFrame with a DatetimeIndex.

    PJM files have two columns: Datetime (US/Eastern, naive) and MW.
    Handles both single-region files (AEP_hourly.csv) and the combined
    multi-region format where a third 'region' column may be present.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    df = pd.read_csv(path, parse_dates=[DATETIME_COL])

    if DATETIME_COL not in df.columns:
        raise ValueError(
            f"Expected column '{DATETIME_COL}' not found. "
            f"Got: {list(df.columns)}"
        )
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Expected column '{TARGET_COL}' not found. "
            f"Got: {list(df.columns)}"
        )

    df = df[[DATETIME_COL, TARGET_COL]].copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.set_index(DATETIME_COL).sort_index()
    df.index.name = DATETIME_COL

    return df
