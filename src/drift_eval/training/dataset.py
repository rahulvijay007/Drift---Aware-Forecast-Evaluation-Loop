import numpy as np
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for multi-step time-series forecasting.

    Each sample is (X, y) where:
        X shape: (input_window, n_features)
        y shape: (output_horizon,) — values of the target feature (index 0)
    """

    def __init__(
        self,
        features: np.ndarray,
        input_window: int = 168,
        output_horizon: int = 24,
        target_idx: int = 0,
    ) -> None:
        self.features = features.astype(np.float32)
        self.input_window = input_window
        self.output_horizon = output_horizon
        self.target_idx = target_idx

    def __len__(self) -> int:
        return max(0, len(self.features) - self.input_window - self.output_horizon + 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_start = idx
        x_end = idx + self.input_window
        y_end = x_end + self.output_horizon

        x = torch.from_numpy(self.features[x_start:x_end])
        y = torch.from_numpy(self.features[x_end:y_end, self.target_idx])
        return x, y


def temporal_split(
    features: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a feature array into train/val/test by temporal order (no shuffling)."""
    n = len(features)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = features[:train_end]
    val = features[train_end:val_end]
    test = features[val_end:]

    return train, val, test
