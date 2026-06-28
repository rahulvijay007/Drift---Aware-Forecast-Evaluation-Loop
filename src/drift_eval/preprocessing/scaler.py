from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from drift_eval.config.constants import TARGET_COL


class ScalerManager:
    """Wraps MinMaxScaler with fit/transform/inverse on the target column.

    The scaler is fit exclusively on the training split to prevent data leakage.
    Non-target columns (features) are passed through as-is since they are
    computed from the scaled target or are bounded (cyclical, boolean).
    """

    def __init__(self) -> None:
        self._scaler = MinMaxScaler(feature_range=(0, 1))
        self._fitted = False

    def fit_transform(self, series: pd.Series) -> np.ndarray:
        """Fit on series and return scaled values as 1-D array."""
        values = series.values.reshape(-1, 1)
        scaled = self._scaler.fit_transform(values).flatten()
        self._fitted = True
        return scaled

    def transform(self, series: pd.Series) -> np.ndarray:
        """Apply previously fitted scaler. Raises if not yet fitted."""
        if not self._fitted:
            raise RuntimeError("ScalerManager must be fit before transform.")
        values = series.values.reshape(-1, 1)
        return self._scaler.transform(values).flatten()

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Convert scaled predictions back to original MW values."""
        if not self._fitted:
            raise RuntimeError("ScalerManager must be fit before inverse_transform.")
        arr = np.asarray(arr).reshape(-1, 1)
        return self._scaler.inverse_transform(arr).flatten()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self._scaler, "fitted": self._fitted}, path)

    @classmethod
    def load(cls, path: Path) -> "ScalerManager":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Scaler not found at {path}")
        data = joblib.load(path)
        instance = cls()
        instance._scaler = data["scaler"]
        instance._fitted = data["fitted"]
        return instance
