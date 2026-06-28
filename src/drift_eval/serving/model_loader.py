import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import structlog

from drift_eval.config.settings import Settings
from drift_eval.drift.monitor import DriftMonitor
from drift_eval.drift.ood_detector import OODDetector
from drift_eval.features.pipeline import FeaturePipeline
from drift_eval.models.registry import load_model_from_mlflow
from drift_eval.preprocessing.scaler import ScalerManager

log = structlog.get_logger(__name__)


class ModelLoader:
    """Singleton that loads model + scaler + OOD detector once at API startup.

    Loading on every request adds hundreds of milliseconds of latency from
    disk I/O and MLflow artifact resolution. This class initialises once and
    reuses the loaded objects for the lifetime of the Flask process.
    """

    _instance: "ModelLoader | None" = None

    def __init__(self) -> None:
        self.model = None
        self.scaler: ScalerManager | None = None
        self.ood_detector: OODDetector | None = None
        self.feature_pipeline: FeaturePipeline | None = None
        self.model_name: str | None = None
        self.model_version: str | None = None
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._initialized = False

    @classmethod
    def get_instance(cls) -> "ModelLoader":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(self, settings: Settings, model_name: str, stage: str = "Production") -> None:
        log.info("ModelLoader.initialize", model_name=model_name, device=str(self.device))

        self.model = load_model_from_mlflow(model_name=model_name, stage=stage)
        self.model.eval()
        self.model.to(self.device)

        scaler_path = settings.data_processed_dir / "scaler.pkl"
        self.scaler = ScalerManager.load(scaler_path)

        ood_path = settings.data_processed_dir / "ood_detector.json"
        self.ood_detector = OODDetector.load(ood_path)

        feature_cols_path = settings.data_processed_dir / "feature_columns.json"
        self.feature_pipeline = FeaturePipeline.from_feature_columns(feature_cols_path)

        self.model_name = model_name
        self.model_version = "Production"
        self._initialized = True
        log.info("ModelLoader.initialize: ready", device=str(self.device))

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def predict(
        self,
        observations: list[dict],
        settings: Settings,
    ) -> dict:
        """Run inference on a list of observation dicts.

        Returns a dict matching PredictResponse schema fields.
        """
        if not self._initialized:
            raise RuntimeError("ModelLoader not initialized — call initialize() at startup.")

        df = pd.DataFrame(observations)
        df["Datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.set_index("Datetime").sort_index()

        # Scale the MW column using the fitted scaler
        df["MW"] = self.scaler.transform(df["MW"])

        # Run feature pipeline (transform only, no refit)
        df_features = self.feature_pipeline.transform(df)
        feature_arr = self.feature_pipeline.to_numpy(df_features)

        # Use the last input_window rows
        input_window = 168
        if len(feature_arr) < input_window:
            raise ValueError(
                f"Need at least {input_window} valid feature rows after pipeline; "
                f"got {len(feature_arr)}"
            )

        x = torch.from_numpy(feature_arr[-input_window:]).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                y_scaled = self.model(x).cpu().numpy().squeeze()
        latency_ms = (time.perf_counter() - t0) * 1000

        y_mw = self.scaler.inverse_transform(y_scaled).tolist()

        # Build horizon timestamps from last observed timestamp
        last_ts = df.index[-1]
        horizon_ts = [
            (last_ts + timedelta(hours=i + 1)).isoformat()
            for i in range(len(y_mw))
        ]

        # OOD check on last input row
        last_feature_row = df_features.iloc[-1]
        ood_flags = self.ood_detector.detect(last_feature_row)

        # Latest drift status from disk
        drift_status = self._get_drift_status(settings)

        return {
            "forecast_mw": y_mw,
            "horizon_timestamps": horizon_ts,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "inference_latency_ms": round(latency_ms, 2),
            "ood_flags": ood_flags,
            "drift_status": drift_status,
        }

    def _get_drift_status(self, settings: Settings) -> str:
        try:
            from drift_eval.drift.monitor import DriftMonitor
            report = DriftMonitor.load_latest_report(
                settings.data_baselines_dir / "drift_reports"
            )
            if report:
                return report.overall_status
        except Exception:
            pass
        return "UNKNOWN"
