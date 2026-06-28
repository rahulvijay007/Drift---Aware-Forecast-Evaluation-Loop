import pandas as pd
import numpy as np
import pytest

from drift_eval.features.lag_features import add_lag_features


def _make_df(n=200):
    idx = pd.date_range("2018-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"MW": np.arange(n, dtype=float)}, index=idx)


def test_lag_1_shifts_by_one():
    df = _make_df()
    result = add_lag_features(df, lags=[1])
    assert result["MW_lag_1"].iloc[1] == df["MW"].iloc[0]
    assert result["MW_lag_1"].iloc[5] == df["MW"].iloc[4]


def test_lag_168_first_rows_are_nan():
    df = _make_df(200)
    result = add_lag_features(df, lags=[168])
    assert result["MW_lag_168"].iloc[:168].isna().all()
    assert not result["MW_lag_168"].iloc[168:].isna().any()


def test_creates_all_requested_lag_columns():
    df = _make_df()
    result = add_lag_features(df, lags=[1, 24, 48])
    for lag in [1, 24, 48]:
        assert f"MW_lag_{lag}" in result.columns


def test_does_not_mutate_original():
    df = _make_df()
    original_cols = list(df.columns)
    add_lag_features(df, lags=[1, 24])
    assert list(df.columns) == original_cols
