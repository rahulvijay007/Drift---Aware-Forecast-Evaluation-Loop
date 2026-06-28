"""Evaluate the production model on the test split."""

import argparse

import mlflow
import pandas as pd
import torch
from torch.utils.data import DataLoader

import structlog

from drift_eval.config.constants import TARGET_COL
from drift_eval.config.settings import get_settings
from drift_eval.evaluation.evaluator import WeeklyEvaluator
from drift_eval.features.pipeline import FeaturePipeline
from drift_eval.models.registry import load_model_from_mlflow
from drift_eval.preprocessing.scaler import ScalerManager
from drift_eval.training.dataset import TimeSeriesDataset, temporal_split

log = structlog.get_logger(__name__)


def main(model_name: str = "EnergyLSTM", stage: str = "Production") -> None:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model + scaler
    model = load_model_from_mlflow(model_name=model_name, stage=stage)
    model.to(device)
    scaler = ScalerManager.load(settings.data_processed_dir / "scaler.pkl")

    # Load test data
    df_features = pd.read_parquet(settings.data_processed_dir / "features_hourly.parquet")
    pipeline = FeaturePipeline.from_feature_columns(
        settings.data_processed_dir / "feature_columns.json"
    )
    feat_arr = pipeline.to_numpy(df_features)
    target_idx = pipeline.feature_columns.index(TARGET_COL)

    _, _, test_arr = temporal_split(feat_arr, settings.train_ratio, settings.val_ratio)

    test_ds = TimeSeriesDataset(test_arr, settings.input_window, settings.output_horizon, target_idx)
    test_loader = DataLoader(test_ds, batch_size=settings.batch_size, shuffle=False, num_workers=0)

    evaluator = WeeklyEvaluator(scaler=scaler)

    with mlflow.start_run():
        mlflow.set_tag("evaluation_split", "test")
        result = evaluator.run(model, test_loader, "test", device)

    log.info(
        "evaluate: results",
        rmse=round(result.rmse, 2),
        mae=round(result.mae, 2),
        mape=round(result.mape, 2),
        smape=round(result.smape, 2),
        n_samples=result.n_samples,
    )
    print(f"\nTest Set Evaluation — {model_name} ({stage})")
    print(f"  RMSE:  {result.rmse:.2f} MW")
    print(f"  MAE:   {result.mae:.2f} MW")
    print(f"  MAPE:  {result.mape:.2f}%")
    print(f"  sMAPE: {result.smape:.2f}%")
    print(f"  N:     {result.n_samples}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate production model on test split")
    parser.add_argument("--model", default="EnergyLSTM")
    parser.add_argument("--stage", default="Production")
    args = parser.parse_args()
    main(model_name=args.model, stage=args.stage)
