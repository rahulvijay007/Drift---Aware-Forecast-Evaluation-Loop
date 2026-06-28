import pandas as pd
import structlog

from drift_eval.config.constants import GAP_LONG, TARGET_COL

log = structlog.get_logger(__name__)


def impute_gaps(
    df: pd.DataFrame,
    gap_df: pd.DataFrame,
    gap_short_hours: int,
    gap_long_hours: int,
) -> pd.DataFrame:
    """Fill gaps in the hourly series.

    - SHORT gaps (≤ gap_short_hours): filled with time-based linear interpolation.
    - LONG gaps (> gap_short_hours): left as NaN; a boolean flag column
      ``MW_long_gap_flag`` is set to True for those rows.

    Returns a DataFrame on the full hourly grid.
    """
    full_idx = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h",
        tz=df.index.tz,
    )
    result = df.reindex(full_idx)
    result.index.name = df.index.name

    result["MW_long_gap_flag"] = False

    if gap_df.empty:
        result[TARGET_COL] = result[TARGET_COL].interpolate(method="time")
        return result

    long_gaps = gap_df[gap_df["classification"] == GAP_LONG]
    for _, row in long_gaps.iterrows():
        mask = (result.index >= row["gap_start"]) & (result.index < row["gap_end"])
        result.loc[mask, "MW_long_gap_flag"] = True

    short_mask = ~result["MW_long_gap_flag"]
    result.loc[short_mask, TARGET_COL] = (
        result.loc[short_mask, TARGET_COL].interpolate(method="time")
    )

    n_short = result[short_mask][TARGET_COL].isna().sum()
    n_long = result["MW_long_gap_flag"].sum()
    log.info(
        "impute_gaps: complete",
        short_gaps_remaining_nan=int(n_short),
        long_gap_rows_flagged=int(n_long),
    )

    return result
