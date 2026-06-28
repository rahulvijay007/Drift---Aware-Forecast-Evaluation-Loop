import json
from pathlib import Path

import numpy as np
import pandas as pd


class OODDetector:
    """Per-feature out-of-distribution detector using percentile bounds.

    Fits [q_low, q_high] at the 1st and 99th percentile from training data.
    A live observation is flagged OOD if any feature value is outside these bounds.
    The bounds are saved as JSON for reproducibility and API use.
    """

    def __init__(self) -> None:
        self._bounds: dict[str, tuple[float, float]] = {}

    def fit(
        self,
        df: pd.DataFrame,
        lower_pct: float = 1.0,
        upper_pct: float = 99.0,
    ) -> None:
        for col in df.columns:
            if df[col].dtype.kind not in ("f", "i"):
                continue
            q_low = float(np.nanpercentile(df[col], lower_pct))
            q_high = float(np.nanpercentile(df[col], upper_pct))
            self._bounds[col] = (q_low, q_high)

    def detect(self, row: pd.Series) -> dict[str, bool]:
        """Return {feature: is_ood} for each feature with known bounds."""
        flags: dict[str, bool] = {}
        for col, (q_low, q_high) in self._bounds.items():
            if col not in row.index:
                continue
            val = row[col]
            flags[col] = bool(val < q_low or val > q_high)
        return flags

    def detect_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply detect() to each row of a DataFrame."""
        results = []
        for _, row in df.iterrows():
            results.append(self.detect(row))
        return pd.DataFrame(results, index=df.index)

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        return dict(self._bounds)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: list(v) for k, v in self._bounds.items()}
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "OODDetector":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"OODDetector bounds not found at {path}")
        with open(path) as f:
            raw = json.load(f)
        instance = cls()
        instance._bounds = {k: tuple(v) for k, v in raw.items()}
        return instance
