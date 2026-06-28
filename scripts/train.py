"""Train LSTM or Transformer model and register in MLflow."""

import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import structlog

from drift_eval.config.constants import MLFLOW_TAG_ARCH, TARGET_COL
from drift_eval.config.settings import get_settings
from drift_eval.features.pipeline import FeaturePipeline
from drift_eval.models.lstm import EnergyLSTM
from drift_eval.models.transformer import EnergyTransformer
from drift_eval.models.registry import register_model, promote_to_production
from drift_eval.training.dataset import TimeSeriesDataset, temporal_split
from drift_eval.training.trainer import Trainer

log = structlog.get_logger(__name__)


def build_model(arch: str, n_features: int, settings) -> torch.nn.Module:
    if arch == "lstm":
        return EnergyLSTM(
            n_features=n_features,
            hidden_size=settings.lstm_hidden_size,
            num_layers=settings.lstm_num_layers,
            output_horizon=settings.output_horizon,
            dropout=settings.lstm_dropout,
        )
    elif arch == "transformer":
        return EnergyTransformer(
            n_features=n_features,
            d_model=settings.transformer_d_model,
            nhead=settings.transformer_nhead,
            num_encoder_layers=settings.transformer_num_layers,
            dim_feedforward=settings.transformer_dim_feedforward,
            dropout=settings.transformer_dropout,
            max_seq_len=settings.input_window,
            output_horizon=settings.output_horizon,
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}. Choose 'lstm' or 'transformer'.")


def main(arch: str = "lstm", max_epochs: int | None = None, promote: bool = False) -> None:
    settings = get_settings()
    max_epochs = max_epochs or settings.max_epochs

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("train: device", device=str(device))
    if torch.cuda.is_available():
        log.info("train: GPU", name=torch.cuda.get_device_name(0))

    # Load features
    features_path = settings.data_processed_dir / "features_hourly.parquet"
    df_features = pd.read_parquet(features_path)
    pipeline = FeaturePipeline.from_feature_columns(
        settings.data_processed_dir / "feature_columns.json"
    )
    feat_arr = pipeline.to_numpy(df_features)
    n_features = feat_arr.shape[1]

    train_arr, val_arr, test_arr = temporal_split(feat_arr, settings.train_ratio, settings.val_ratio)

    log.info("train: data split", train=len(train_arr), val=len(val_arr), test=len(test_arr))

    target_idx = pipeline.feature_columns.index(TARGET_COL)

    train_ds = TimeSeriesDataset(train_arr, settings.input_window, settings.output_horizon, target_idx)
    val_ds = TimeSeriesDataset(val_arr, settings.input_window, settings.output_horizon, target_idx)

    train_loader = DataLoader(train_ds, batch_size=settings.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=settings.batch_size, shuffle=False, num_workers=0)

    model = build_model(arch, n_features, settings)
    log.info("train: model", arch=arch, params=model.count_parameters())

    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        max_epochs=max_epochs,
        early_stopping_patience=settings.early_stopping_patience,
        grad_clip_norm=settings.grad_clip_norm,
        grad_accumulation_steps=settings.grad_accumulation_steps,
    )

    with mlflow.start_run() as run:
        mlflow.set_tag(MLFLOW_TAG_ARCH, arch)
        mlflow.log_params({
            "architecture": arch,
            "n_features": n_features,
            "input_window": settings.input_window,
            "output_horizon": settings.output_horizon,
            "batch_size": settings.batch_size,
        })

        log.info("train: starting fit")
        history = trainer.fit(train_loader, val_loader)

        log.info(
            "train: complete",
            best_val_loss=round(history.best_val_loss, 6),
            best_epoch=history.best_epoch,
            total_epochs=history.total_epochs,
        )

        # Log model artifact
        mlflow.pytorch.log_model(model, artifact_path="model")

        run_id = run.info.run_id

    # Register in model registry
    model_name = model.model_name
    version = register_model(run_id, "model", model_name)
    log.info("train: registered", model_name=model_name, version=version)

    if promote:
        promote_to_production(model_name, version)
        log.info("train: promoted to Production", model_name=model_name, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train energy forecasting model")
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--promote", action="store_true", help="Auto-promote to Production after training")
    args = parser.parse_args()
    main(arch=args.model, max_epochs=args.max_epochs, promote=args.promote)
