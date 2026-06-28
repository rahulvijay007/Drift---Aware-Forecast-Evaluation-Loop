from dataclasses import dataclass
from datetime import datetime

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

import structlog

from drift_eval.config.constants import MLFLOW_TAG_EVAL_WEEK, MLFLOW_TAG_RETRAIN
from drift_eval.evaluation.metrics import all_metrics
from drift_eval.preprocessing.scaler import ScalerManager

log = structlog.get_logger(__name__)


@dataclass
class EvalResult:
    week_label: str
    rmse: float
    mae: float
    mape: float
    smape: float
    n_samples: int
    timestamp: str


class WeeklyEvaluator:
    """Compute and log evaluation metrics on a data window."""

    def __init__(self, scaler: ScalerManager) -> None:
        self.scaler = scaler

    def run(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        week_label: str,
        device: torch.device,
    ) -> EvalResult:
        model.eval()
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    pred = model(x).cpu().numpy()
                all_preds.append(pred)
                all_targets.append(y.numpy())

        preds = np.concatenate(all_preds, axis=0).flatten()
        targets = np.concatenate(all_targets, axis=0).flatten()

        # Inverse-transform to original MW scale for interpretable metrics
        preds_mw = self.scaler.inverse_transform(preds)
        targets_mw = self.scaler.inverse_transform(targets)

        m = all_metrics(targets_mw, preds_mw)
        result = EvalResult(
            week_label=week_label,
            rmse=m["rmse"],
            mae=m["mae"],
            mape=m["mape"],
            smape=m["smape"],
            n_samples=len(preds_mw),
            timestamp=datetime.utcnow().isoformat(),
        )

        mlflow.log_metrics(
            {"eval_rmse": result.rmse, "eval_mae": result.mae, "eval_mape": result.mape},
        )
        mlflow.set_tag(MLFLOW_TAG_EVAL_WEEK, week_label)

        log.info(
            "WeeklyEvaluator.run",
            week=week_label,
            rmse=round(result.rmse, 2),
            mae=round(result.mae, 2),
            mape=round(result.mape, 2),
        )

        return result

    @staticmethod
    def check_mape_trend(history: list[float], window: int = 3) -> bool:
        """Return True if MAPE is monotonically rising over the last ``window`` weeks."""
        if len(history) < window:
            return False
        recent = history[-window:]
        rising = all(recent[i] < recent[i + 1] for i in range(len(recent) - 1))
        if rising:
            log.warning(
                "MAPE rising trend detected — retraining recommended",
                history=recent,
            )
            mlflow.set_tag(MLFLOW_TAG_RETRAIN, "True")
        return rising
