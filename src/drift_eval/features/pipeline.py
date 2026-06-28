import json
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from drift_eval.config.constants import LAG_STEPS, TARGET_COL
from drift_eval.features.calendar import add_holiday_flag
from drift_eval.features.cyclical import add_cyclical_features
from drift_eval.features.lag_features import add_lag_features
from drift_eval.features.rolling_stats import add_rolling_stats
from drift_eval.preprocessing.scaler import ScalerManager

log = structlog.get_logger(__name__)


class FeaturePipeline:
    """Orchestrates all feature-engineering steps in a consistent order.

    Usage:
        # Training
        pipeline = FeaturePipeline()
        df_features = pipeline.fit_transform(df_scaled, target_col="MW")
        pipeline.save_feature_columns(path)

        # Inference / validation
        pipeline = FeaturePipeline.from_feature_columns(path)
        df_features = pipeline.transform(df_live)
    """

    def __init__(self, feature_columns: list[str] | None = None) -> None:
        self._feature_columns: list[str] | None = feature_columns

    @property
    def feature_columns(self) -> list[str]:
        if self._feature_columns is None:
            raise RuntimeError("FeaturePipeline has not been fit yet.")
        return self._feature_columns

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_col: str = TARGET_COL,
    ) -> pd.DataFrame:
        """Run all feature steps, drop NaN warmup rows, record column order."""
        df = self._apply_all(df, target_col)
        df = df.dropna()

        non_feature_cols = {"MW_long_gap_flag"}
        self._feature_columns = [c for c in df.columns if c not in non_feature_cols]

        log.info(
            "FeaturePipeline.fit_transform",
            n_rows=len(df),
            n_features=len(self._feature_columns),
        )
        return df[self._feature_columns]

    def transform(self, df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
        """Apply feature steps to new data using the fitted column order.

        Drops NaN rows and reindexes to the recorded feature column list.
        """
        df = self._apply_all(df, target_col)
        df = df.dropna(subset=[c for c in self.feature_columns if c in df.columns])
        return df.reindex(columns=self.feature_columns, fill_value=0.0)

    def _apply_all(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        df = add_lag_features(df, lags=LAG_STEPS, target_col=target_col)
        df = add_rolling_stats(df, target_col=target_col)
        df = add_cyclical_features(df)
        df = add_holiday_flag(df)
        return df

    def save_feature_columns(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.feature_columns, f, indent=2)
        log.info("FeaturePipeline: saved feature columns", path=str(path))

    @classmethod
    def from_feature_columns(cls, path: Path) -> "FeaturePipeline":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Feature columns file not found: {path}")
        with open(path) as f:
            columns = json.load(f)
        return cls(feature_columns=columns)

    def to_numpy(self, df: pd.DataFrame) -> np.ndarray:
        """Return feature values as a 2-D numpy array (n_rows, n_features)."""
        return df[self.feature_columns].to_numpy(dtype=np.float32)
