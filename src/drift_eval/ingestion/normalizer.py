import pandas as pd
import structlog

log = structlog.get_logger(__name__)


def normalize_to_utc(df: pd.DataFrame, source_tz: str = "US/Eastern") -> pd.DataFrame:
    """Convert a DataFrame with naive timestamps to UTC.

    PJM data uses US/Eastern, which has DST transitions that produce:
    - Duplicate timestamps on fall-back (clocks go back): marked NaT with ambiguous='NaT'
    - Missing timestamps on spring-forward (clocks skip ahead): marked NaT with nonexistent='NaT'

    NaT rows are dropped here — the imputer will fill the resulting gap.
    """
    if df.index.tz is not None:
        log.info("normalize_to_utc: index already tz-aware, converting directly to UTC")
        df = df.copy()
        df.index = df.index.tz_convert("UTC")
        return df

    df = df.copy()
    localized = df.index.tz_localize(
        source_tz,
        ambiguous="NaT",
        nonexistent="NaT",
    )

    nat_mask = localized.isna()
    n_nat = nat_mask.sum()
    if n_nat > 0:
        log.warning(
            "normalize_to_utc: dropping ambiguous/nonexistent DST timestamps",
            count=int(n_nat),
        )

    df.index = localized
    df = df[~nat_mask]
    df.index = df.index.tz_convert("UTC")
    df.index.name = "Datetime"

    return df
