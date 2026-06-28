import numpy as np
import pandas as pd

from drift_eval.ingestion.validator import detect_gaps
from drift_eval.preprocessing.imputer import impute_gaps


def _make_df(mw_values):
    idx = pd.date_range("2018-01-01", periods=len(mw_values), freq="h", tz="UTC")
    return pd.DataFrame({"MW": mw_values}, index=idx)


def test_short_gap_interpolated():
    mw = [10000.0, 10000.0, float("nan"), 10000.0, 10000.0]
    df = _make_df(mw).dropna()
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    result = impute_gaps(df, gap_df, gap_short_hours=6, gap_long_hours=48)
    assert result["MW"].isna().sum() == 0
    assert result["MW_long_gap_flag"].sum() == 0


def test_long_gap_flagged_and_not_interpolated():
    mw = [10000.0] * 3 + [float("nan")] * 72 + [10000.0] * 3
    df = _make_df(mw).dropna()
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    result = impute_gaps(df, gap_df, gap_short_hours=6, gap_long_hours=48)
    assert result["MW_long_gap_flag"].sum() > 0
    flagged_rows = result[result["MW_long_gap_flag"]]
    assert flagged_rows["MW"].isna().all()


def test_no_gaps_returns_full_series():
    df = _make_df([10000.0] * 10)
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    result = impute_gaps(df, gap_df, gap_short_hours=6, gap_long_hours=48)
    assert len(result) == 10
    assert result["MW"].isna().sum() == 0
