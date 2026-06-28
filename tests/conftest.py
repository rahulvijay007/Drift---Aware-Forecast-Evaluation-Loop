"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def sample_hourly_df() -> pd.DataFrame:
    """700-row synthetic hourly DataFrame with UTC DatetimeIndex and MW column."""
    idx = pd.date_range("2018-01-01", periods=700, freq="h", tz="UTC")
    np.random.seed(42)
    # Simulate diurnal + weekly seasonality
    hour_effect = 5000 * np.sin(2 * np.pi * np.arange(700) / 24)
    week_effect = 2000 * np.sin(2 * np.pi * np.arange(700) / 168)
    noise = np.random.randn(700) * 500
    mw = 12000 + hour_effect + week_effect + noise
    return pd.DataFrame({"MW": mw}, index=idx)


@pytest.fixture
def sample_features_df(sample_hourly_df) -> pd.DataFrame:
    """Feature-engineered DataFrame from sample_hourly_df (via FeaturePipeline)."""
    from drift_eval.features.pipeline import FeaturePipeline
    pipeline = FeaturePipeline()
    return pipeline.fit_transform(sample_hourly_df, target_col="MW")


@pytest.fixture
def sample_feature_array(sample_features_df) -> np.ndarray:
    from drift_eval.features.pipeline import FeaturePipeline
    pipeline = FeaturePipeline()
    pipeline.fit_transform(
        pd.DataFrame(
            {"MW": sample_features_df.iloc[:, 0].values},
            index=sample_features_df.index,
        )
    )
    return sample_features_df.to_numpy(dtype=np.float32)


@pytest.fixture
def cpu_device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def mock_model_loader(mocker):
    """Mock ModelLoader so Flask tests don't need real MLflow artifacts."""
    from unittest.mock import MagicMock
    loader = MagicMock()
    loader.is_ready = True
    loader.model_name = "EnergyLSTM"
    loader.model_version = "1"
    loader.predict.return_value = {
        "forecast_mw": [12000.0] * 24,
        "horizon_timestamps": ["2018-01-08T00:00:00+00:00"] * 24,
        "model_name": "EnergyLSTM",
        "model_version": "1",
        "inference_latency_ms": 5.0,
        "ood_flags": {},
        "drift_status": "GREEN",
    }
    return loader
