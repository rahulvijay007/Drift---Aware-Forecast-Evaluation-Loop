import json
import numpy as np
import pandas as pd
import pytest

from drift_eval.features.pipeline import FeaturePipeline


def _make_hourly_df(n=800):
    idx = pd.date_range("2018-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    mw = 10000 + rng.standard_normal(n) * 1000
    return pd.DataFrame({"MW": mw}, index=idx)


def test_pipeline_produces_expected_columns():
    df = _make_hourly_df()
    pipeline = FeaturePipeline()
    result = pipeline.fit_transform(df)

    for col in ["MW", "MW_lag_1", "MW_lag_24", "MW_lag_48", "MW_lag_168",
                "MW_rolling_mean_7d", "MW_rolling_std_30d",
                "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "month_sin", "month_cos", "is_holiday"]:
        assert col in result.columns, f"Missing column: {col}"


def test_pipeline_no_nan_after_dropna():
    df = _make_hourly_df()
    pipeline = FeaturePipeline()
    result = pipeline.fit_transform(df)
    assert not result.isna().any().any()


def test_pipeline_saves_and_loads_feature_columns(tmp_path):
    df = _make_hourly_df()
    pipeline = FeaturePipeline()
    pipeline.fit_transform(df)
    path = tmp_path / "feature_columns.json"
    pipeline.save_feature_columns(path)

    loaded = FeaturePipeline.from_feature_columns(path)
    assert loaded.feature_columns == pipeline.feature_columns


def test_pipeline_transform_matches_fit_transform():
    df = _make_hourly_df(1000)
    split = 800

    pipeline = FeaturePipeline()
    train_result = pipeline.fit_transform(df.iloc[:split])

    # transform on last 300 rows should produce same columns
    val_result = pipeline.transform(df.iloc[split - 168:])  # include warmup
    assert list(val_result.columns) == list(train_result.columns)


def test_pipeline_row_count_reduced_by_warmup():
    n = 800
    df = _make_hourly_df(n)
    pipeline = FeaturePipeline()
    result = pipeline.fit_transform(df)
    # Largest lag is 168, so at most 168 rows dropped at start
    assert len(result) <= n
    assert len(result) >= n - 168
