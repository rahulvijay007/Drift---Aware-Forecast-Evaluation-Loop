from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ForecastModel(ABC, nn.Module):
    """Base class for all forecasting models."""

    def __init__(self) -> None:
        super().__init__()

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable name for MLflow registration."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, n_features).

        Returns:
            Forecast tensor of shape (batch, output_horizon).
        """

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def device_info(self) -> str:
        try:
            param = next(self.parameters())
            return str(param.device)
        except StopIteration:
            return "unknown"
