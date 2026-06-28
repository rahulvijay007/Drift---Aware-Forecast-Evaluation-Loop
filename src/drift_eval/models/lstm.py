import torch
import torch.nn as nn

from drift_eval.models.base import ForecastModel


class EnergyLSTM(ForecastModel):
    """2-layer stacked LSTM for multi-step energy forecasting.

    Architecture:
        Input:  (batch, seq_len=168, n_features)
        LSTM:   2 layers, hidden_size=128, dropout=0.2 between layers
        Head:   Linear(128 → output_horizon) applied to final hidden state h_n[-1]
        Output: (batch, output_horizon=24)

    Peak VRAM with AMP (batch=64, seq=168, ~35 features): ~320 MB.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_horizon: int = 24,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, output_horizon)

    @property
    def model_name(self) -> str:
        return "EnergyLSTM"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers, batch, hidden_size) — take last layer
        out = self.head(h_n[-1])  # (batch, output_horizon)
        return out
