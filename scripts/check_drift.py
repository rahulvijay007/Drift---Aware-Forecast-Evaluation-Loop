"""Run daily PSI drift check or weekly MAPE evaluation."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import mlflow
import pandas as pd
import torch
from torch.utils.data import DataLoader

import structlog

from drift_eval.config.constants import TARGET_COL
from drift_eval.config.settings import get_settings
from drift_eval.drift.monitor import DriftMonitor
from drift_eval.evaluation.evaluator import WeeklyEvaluator
from drift_eval.features.pipeline import FeaturePipeline
from drift_eval.models.registry import load_model_from_mlflow
from drift_eval.preprocessing.scaler import ScalerManager
from drift_eval.training.dataset import TimeSeriesDataset

log = structlog.get_logger(__name__)


def run_daily(date_label: str, window_days: int = 1) -> None:
    settings = get_settings()

    df_features = pd.read_parquet(settings.data_processed_dir / "features_hourly.parquet")
    baseline_df = pd.read_parquet(settings.data_baselines_dir / "feature_baselines.parquet")
    pipeline = FeaturePipeline.from_feature_columns(
        settings.data_processed_dir / "feature_columns.json"
    )

    # Filter current window (last N days)
    cutoff_date = pd.Timestamp(date_label, tz="UTC")
    window_start = cutoff_date - timedelta(days=window_days)
    current_window = df_features[
        (df_features.index >= window_start) & (df_features.index <= cutoff_date)
    ] if df_features.index.tz else df_features.iloc[-24 * window_days:]

    monitor = DriftMonitor(
        baseline_df=baseline_df,
        reports_dir=settings.data_baselines_dir / "drift_reports",
        psi_threshold=settings.psi_threshold,
        psi_buckets=settings.psi_buckets,
    )

    report = monitor.daily_check(current_window, date_label=date_label)

    print(f"\nDrift Report — {date_label}")
    print(f"  Overall status: {report.overall_status}")
    if report.flagged_features:
        print(f"  Flagged features ({len(report.flagged_features)}):")
        for f in report.flagged_features:
            print(f"    {f}: PSI={report.psi_scores[f]:.4f}")
    else:
        print("  No features flagged (PSI < 0.2)")


def run_weekly(date_label: str, model_name: str = "EnergyLSTM") -> None:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_mlflow(model_name=model_name, stage="Production")
    model.to(device)
    scaler = ScalerManager.load(settings.data_processed_dir / "scaler.pkl")

    df_features = pd.read_parquet(settings.data_processed_dir / "features_hourly.parquet")
    pipeline = FeaturePipeline.from_feature_columns(
        settings.data_processed_dir / "feature_columns.json"
    )
    feat_arr = pipeline.to_numpy(df_features)
    target_idx = pipeline.feature_columns.index(TARGET_COL)

    # Use last week's data
    week_arr = feat_arr[-168 * 2:]  # ~2 weeks for enough windows
    week_ds = TimeSeriesDataset(week_arr, settings.input_window, settings.output_horizon, target_idx)

    if len(week_ds) == 0:
        print("Not enough data for weekly evaluation (need at least 168+24 rows).")
        return

    week_loader = DataLoader(week_ds, batch_size=settings.batch_size, shuffle=False, num_workers=0)
    evaluator = WeeklyEvaluator(scaler=scaler)

    with mlflow.start_run():
        result = evaluator.run(model, week_loader, date_label, device)

    print(f"\nWeekly Evaluation — {date_label}")
    print(f"  RMSE:  {result.rmse:.2f} MW")
    print(f"  MAE:   {result.mae:.2f} MW")
    print(f"  MAPE:  {result.mape:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run drift check or weekly evaluation")
    parser.add_argument("--date", required=True, help="Date label YYYY-MM-DD")
    parser.add_argument("--mode", choices=["daily", "weekly"], default="daily")
    parser.add_argument("--window-days", type=int, default=1)
    parser.add_argument("--model", default="EnergyLSTM")
    args = parser.parse_args()

    if args.mode == "daily":
        run_daily(args.date, args.window_days)
    else:
        run_weekly(args.date, args.model)
