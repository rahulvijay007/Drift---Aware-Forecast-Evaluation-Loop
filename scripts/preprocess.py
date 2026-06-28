"""Preprocess interim parquet → scaled features parquet + artifacts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from drift_eval.config.constants import TARGET_COL
from drift_eval.config.settings import get_settings
from drift_eval.features.pipeline import FeaturePipeline
from drift_eval.preprocessing.resampler import resample_daily, resample_weekly
from drift_eval.preprocessing.scaler import ScalerManager
from drift_eval.training.dataset import temporal_split
from drift_eval.drift.ood_detector import OODDetector

log = structlog.get_logger(__name__)


def main(input_path: Path | None = None) -> None:
    settings = get_settings()
    input_path = input_path or (settings.data_interim_dir / "pjm_hourly_clean.parquet")
    processed_dir = settings.data_processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    settings.data_baselines_dir.mkdir(parents=True, exist_ok=True)

    log.info("preprocess: loading", path=str(input_path))
    df = pd.read_parquet(input_path)

    # Multi-resolution aggregations (saved for reference / notebooks)
    log.info("preprocess: computing daily and weekly aggregations")
    daily_df = resample_daily(df)
    weekly_df = resample_weekly(df)
    daily_df.to_parquet(processed_dir / "pjm_daily.parquet")
    weekly_df.to_parquet(processed_dir / "pjm_weekly.parquet")

    # Temporal split to fit scaler only on training portion
    n = len(df)
    train_end = int(n * settings.train_ratio)
    train_df = df.iloc[:train_end]

    log.info("preprocess: fitting scaler on training split", train_rows=train_end)
    scaler = ScalerManager()
    train_scaled = scaler.fit_transform(train_df[TARGET_COL])

    # Scale full series
    all_scaled = scaler.transform(df[TARGET_COL])
    df_scaled = df.copy()
    df_scaled[TARGET_COL] = all_scaled

    scaler.save(processed_dir / "scaler.pkl")
    log.info("preprocess: scaler saved")

    # Feature engineering on full scaled series
    log.info("preprocess: running feature pipeline")
    pipeline = FeaturePipeline()
    df_features = pipeline.fit_transform(df_scaled, target_col=TARGET_COL)

    df_features.to_parquet(processed_dir / "features_hourly.parquet")
    pipeline.save_feature_columns(processed_dir / "feature_columns.json")
    log.info(
        "preprocess: features saved",
        rows=len(df_features),
        features=len(pipeline.feature_columns),
    )

    # Save training-split baseline distributions for PSI
    feat_arr = pipeline.to_numpy(df_features)
    train_feat, _, _ = temporal_split(feat_arr, settings.train_ratio, settings.val_ratio)
    train_feat_df = pd.DataFrame(train_feat, columns=pipeline.feature_columns)
    baseline_path = settings.data_baselines_dir / "feature_baselines.parquet"
    train_feat_df.to_parquet(baseline_path)
    log.info("preprocess: baseline distributions saved", path=str(baseline_path))

    # Fit and save OOD detector bounds
    ood_detector = OODDetector()
    ood_detector.fit(
        train_feat_df,
        lower_pct=settings.ood_lower_pct,
        upper_pct=settings.ood_upper_pct,
    )
    ood_detector.save(processed_dir / "ood_detector.json")
    log.info("preprocess: OOD detector saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess interim parquet to features")
    parser.add_argument("--input", type=Path, default=None, help="Path to pjm_hourly_clean.parquet")
    args = parser.parse_args()
    main(args.input)
