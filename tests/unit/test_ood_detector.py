import json
import numpy as np
import pandas as pd
import pytest

from drift_eval.drift.ood_detector import OODDetector


def _make_training_df(n=500):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "MW": rng.normal(10000, 1000, n),
        "hour_sin": np.sin(2 * np.pi * np.arange(n) / 24),
    })


def test_in_range_not_flagged():
    df = _make_training_df()
    detector = OODDetector()
    detector.fit(df)
    row = df.iloc[250]  # middle of distribution
    flags = detector.detect(row)
    assert not any(flags.values())


def test_extreme_value_flagged():
    df = _make_training_df()
    detector = OODDetector()
    detector.fit(df)
    # Create a row with MW far outside training range
    extreme = df.iloc[0].copy()
    extreme["MW"] = 999_999.0
    flags = detector.detect(extreme)
    assert flags.get("MW") is True


def test_save_and_load(tmp_path):
    df = _make_training_df()
    detector = OODDetector()
    detector.fit(df)
    path = tmp_path / "ood.json"
    detector.save(path)

    loaded = OODDetector.load(path)
    assert set(loaded.bounds.keys()) == set(detector.bounds.keys())
    for col in detector.bounds:
        assert abs(loaded.bounds[col][0] - detector.bounds[col][0]) < 1e-6
