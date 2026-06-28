"""End-to-end smoke test for the full pipeline.

Run with: pytest tests/e2e --run-e2e -v

Requires no external data — generates a synthetic 60-day hourly series,
runs all stages, and asserts no exceptions.
"""

import json
import numpy as np
import pandas as pd
import pytest
import torch


def pytest_addoption(parser):
    parser.addoption("--run-e2e", action="store_true", default=False, help="Run E2E tests")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-e2e"):
        skip = pytest.mark.skip(reason="Pass --run-e2e to run e2e tests")
        for item in items:
            if "e2e" in str(item.fspath):
                item.add_marker(skip)


def _make_synthetic_series(n_hours=60 * 24) -> pd.DataFrame:
    idx = pd.date_range("2018-01-01", periods=n_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(99)
    hour_effect = 5000 * np.sin(2 * np.pi * np.arange(n_hours) / 24)
    mw = 12000 + hour_effect + rng.standard_normal(n_hours) * 500
    return pd.DataFrame({"MW": mw}, index=idx)


@pytest.mark.e2e
def test_full_pipeline_no_exceptions(tmp_path):
    from drift_eval.config.settings import Settings
    from drift_eval.features.pipeline import FeaturePipeline
    from drift_eval.models.lstm import EnergyLSTM
    from drift_eval.preprocessing.scaler import ScalerManager
    from drift_eval.drift.monitor import DriftMonitor
    from drift_eval.drift.ood_detector import OODDetector
    from drift_eval.training.dataset import TimeSeriesDataset, temporal_split
    from drift_eval.training.trainer import Trainer
    from drift_eval.evaluation.evaluator import WeeklyEvaluator
    import mlflow

    settings = Settings(
        data_processed_dir=tmp_path / "processed",
        data_baselines_dir=tmp_path / "baselines",
        mlflow_tracking_uri=f"sqlite:///{tmp_path}/mlruns.db",
        max_epochs=2,
        batch_size=16,
        early_stopping_patience=5,
    )
    settings.data_processed_dir.mkdir(parents=True)
    settings.data_baselines_dir.mkdir(parents=True)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("e2e_test")

    # Stage 1: Synthetic data
    df = _make_synthetic_series()

    # Stage 2: Scale + features
    scaler = ScalerManager()
    df["MW"] = scaler.fit_transform(df["MW"])
    scaler.save(settings.data_processed_dir / "scaler.pkl")

    pipeline = FeaturePipeline()
    df_feat = pipeline.fit_transform(df)
    pipeline.save_feature_columns(settings.data_processed_dir / "feature_columns.json")

    feat_arr = pipeline.to_numpy(df_feat)
    train_arr, val_arr, test_arr = temporal_split(feat_arr, 0.7, 0.15)

    # Save baselines
    pd.DataFrame(train_arr, columns=pipeline.feature_columns).to_parquet(
        settings.data_baselines_dir / "feature_baselines.parquet"
    )

    # OOD detector
    ood = OODDetector()
    ood.fit(pd.DataFrame(train_arr, columns=pipeline.feature_columns))
    ood.save(settings.data_processed_dir / "ood_detector.json")

    # Stage 3: Train LSTM (2 epochs, tiny model)
    n_features = feat_arr.shape[1]
    target_idx = pipeline.feature_columns.index("MW")
    model = EnergyLSTM(n_features=n_features, hidden_size=32, num_layers=1, output_horizon=24, dropout=0.0)
    device = torch.device("cpu")

    train_ds = TimeSeriesDataset(train_arr, 168, 24, target_idx)
    val_ds = TimeSeriesDataset(val_arr, 168, 24, target_idx)
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    with mlflow.start_run():
        trainer = Trainer(model=model, device=device, max_epochs=2, grad_accumulation_steps=1)
        history = trainer.fit(train_loader, val_loader)

    assert history.total_epochs >= 1

    # Stage 4: Drift check
    current_window = df_feat.iloc[-24:]
    baseline_df = pd.read_parquet(settings.data_baselines_dir / "feature_baselines.parquet")
    reports_dir = settings.data_baselines_dir / "drift_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    monitor = DriftMonitor(baseline_df=baseline_df, reports_dir=reports_dir)
    report = monitor.daily_check(current_window, date_label="2018-03-01")
    assert report.overall_status in ("GREEN", "YELLOW", "RED")

    # Stage 5: Evaluation
    test_ds = TimeSeriesDataset(test_arr, 168, 24, target_idx)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
    evaluator = WeeklyEvaluator(scaler=ScalerManager.load(settings.data_processed_dir / "scaler.pkl"))
    with mlflow.start_run():
        result = evaluator.run(model, test_loader, "2018-03-01", device)

    assert result.rmse > 0
    assert np.isfinite(result.mape)
