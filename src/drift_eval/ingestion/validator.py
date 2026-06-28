from dataclasses import dataclass, field

import pandas as pd
import structlog

from drift_eval.config.constants import GAP_LONG, GAP_SHORT, TARGET_COL

log = structlog.get_logger(__name__)


@dataclass
class ValidationReport:
    total_rows: int
    flagged_rows: int
    gap_count: int
    gap_short_count: int
    gap_long_count: int
    total_gap_hours: int
    passed: bool
    messages: list[str] = field(default_factory=list)


def validate_physical_range(
    df: pd.DataFrame,
    min_val: float,
    max_val: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into valid and flagged rows by physical plausibility.

    Returns (valid_df, flagged_df). NaN values are excluded from valid_df
    but not placed in flagged_df — they are handled by the imputer instead.
    """
    col = TARGET_COL
    notna = df[col].notna()
    in_range = df[col].between(min_val, max_val, inclusive="both")

    valid_df = df[notna & in_range].copy()
    flagged_df = df[notna & ~in_range].copy()

    n_flagged = len(flagged_df)
    n_nan = (~notna).sum()

    if n_flagged > 0:
        log.warning(
            "validate_physical_range: out-of-range rows found",
            count=n_flagged,
            min_val=min_val,
            max_val=max_val,
        )
    if n_nan > 0:
        log.info("validate_physical_range: NaN rows found (will be handled by imputer)", count=int(n_nan))

    return valid_df, flagged_df


def detect_gaps(
    df: pd.DataFrame,
    gap_short_hours: int,
    gap_long_hours: int,
) -> pd.DataFrame:
    """Detect gaps in the hourly DatetimeIndex.

    Reindexes df to full hourly frequency and returns a summary DataFrame
    with one row per contiguous gap, classified as SHORT or LONG.
    """
    full_idx = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h",
        tz=df.index.tz,
    )
    df_reindexed = df.reindex(full_idx)
    is_missing = df_reindexed[TARGET_COL].isna()

    gaps = []
    in_gap = False
    gap_start = None

    for ts, missing in zip(df_reindexed.index, is_missing):
        if missing and not in_gap:
            in_gap = True
            gap_start = ts
        elif not missing and in_gap:
            gap_hours = int((ts - gap_start).total_seconds() / 3600)
            classification = GAP_SHORT if gap_hours <= gap_short_hours else GAP_LONG
            gaps.append({
                "gap_start": gap_start,
                "gap_end": ts,
                "gap_hours": gap_hours,
                "classification": classification,
            })
            in_gap = False

    # Handle gap at end of series
    if in_gap:
        ts = df_reindexed.index[-1]
        gap_hours = int((ts - gap_start).total_seconds() / 3600) + 1
        classification = GAP_SHORT if gap_hours <= gap_short_hours else GAP_LONG
        gaps.append({
            "gap_start": gap_start,
            "gap_end": ts,
            "gap_hours": gap_hours,
            "classification": classification,
        })

    gap_df = pd.DataFrame(gaps) if gaps else pd.DataFrame(
        columns=["gap_start", "gap_end", "gap_hours", "classification"]
    )

    log.info(
        "detect_gaps",
        total_gaps=len(gap_df),
        short_gaps=int((gap_df["classification"] == GAP_SHORT).sum()) if len(gap_df) else 0,
        long_gaps=int((gap_df["classification"] == GAP_LONG).sum()) if len(gap_df) else 0,
    )

    return gap_df


def build_validation_report(
    df: pd.DataFrame,
    flagged_df: pd.DataFrame,
    gap_df: pd.DataFrame,
) -> ValidationReport:
    short_count = int((gap_df["classification"] == GAP_SHORT).sum()) if len(gap_df) else 0
    long_count = int((gap_df["classification"] == GAP_LONG).sum()) if len(gap_df) else 0
    total_gap_hours = int(gap_df["gap_hours"].sum()) if len(gap_df) else 0

    messages = []
    if len(flagged_df) > 0:
        messages.append(f"{len(flagged_df)} rows outside physical range")
    if long_count > 0:
        messages.append(f"{long_count} long gaps (>{48}h) flagged for manual review")

    passed = len(flagged_df) == 0 and long_count == 0

    return ValidationReport(
        total_rows=len(df),
        flagged_rows=len(flagged_df),
        gap_count=len(gap_df),
        gap_short_count=short_count,
        gap_long_count=long_count,
        total_gap_hours=total_gap_hours,
        passed=passed,
        messages=messages,
    )
