import numpy as np
import pandas as pd

from drift_eval.features.cyclical import add_cyclical_features


def _make_df():
    idx = pd.date_range("2018-01-01", periods=48, freq="h", tz="UTC")
    return pd.DataFrame({"MW": np.ones(48)}, index=idx)


def test_sin_cos_on_unit_circle():
    df = _make_df()
    result = add_cyclical_features(df)
    for sin_col, cos_col in [("hour_sin", "hour_cos"), ("dow_sin", "dow_cos"), ("month_sin", "month_cos")]:
        norms = result[sin_col] ** 2 + result[cos_col] ** 2
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_midnight_hour_sin_is_zero():
    idx = pd.date_range("2018-01-01 00:00", periods=1, freq="h", tz="UTC")
    df = pd.DataFrame({"MW": [10000.0]}, index=idx)
    result = add_cyclical_features(df)
    assert abs(result["hour_sin"].iloc[0]) < 1e-10


def test_no_nan_in_output():
    df = _make_df()
    result = add_cyclical_features(df)
    cyclical_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    assert not result[cyclical_cols].isna().any().any()


def test_requires_datetime_index():
    df = pd.DataFrame({"MW": [1.0, 2.0]})
    try:
        add_cyclical_features(df)
        assert False, "Expected TypeError"
    except TypeError:
        pass
