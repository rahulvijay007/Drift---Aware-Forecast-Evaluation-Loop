import numpy as np
import pandas as pd
import pytest

from drift_eval.ingestion.validator import detect_gaps, validate_physical_range


def _df(mw_values, start="2018-01-01"):
    idx = pd.date_range(start, periods=len(mw_values), freq="h", tz="UTC")
    return pd.DataFrame({"MW": mw_values}, index=idx)


def test_physical_range_keeps_valid_rows():
    df = _df([10000.0, 12000.0, 15000.0])
    valid, flagged = validate_physical_range(df, min_val=0.0, max_val=80000.0)
    assert len(valid) == 3
    assert len(flagged) == 0


def test_physical_range_filters_negatives():
    df = _df([-1.0, 10000.0, 12000.0])
    valid, flagged = validate_physical_range(df, min_val=0.0, max_val=80000.0)
    assert len(flagged) == 1
    assert -1.0 in flagged["MW"].values


def test_physical_range_filters_above_max():
    df = _df([10000.0, 90000.0])
    valid, flagged = validate_physical_range(df, min_val=0.0, max_val=80000.0)
    assert len(flagged) == 1
    assert 90000.0 in flagged["MW"].values


def test_physical_range_ignores_nan():
    df = _df([float("nan"), 10000.0])
    valid, flagged = validate_physical_range(df, min_val=0.0, max_val=80000.0)
    assert len(valid) == 1
    assert len(flagged) == 0


def test_gap_detection_classifies_short():
    mw = [10000.0] * 5 + [float("nan")] * 3 + [10000.0] * 5
    df = _df(mw)
    df = df.dropna()
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    assert len(gap_df) == 1
    assert gap_df.iloc[0]["classification"] == "SHORT"


def test_gap_detection_classifies_long():
    mw = [10000.0] * 5 + [float("nan")] * 72 + [10000.0] * 5
    df = _df(mw)
    df = df.dropna()
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    assert len(gap_df) == 1
    assert gap_df.iloc[0]["classification"] == "LONG"


def test_gap_detection_no_gaps():
    df = _df([10000.0] * 24)
    gap_df = detect_gaps(df, gap_short_hours=6, gap_long_hours=48)
    assert len(gap_df) == 0
