import torch
import torch.nn as nn

from drift_eval.models.base import ForecastModel


class EnergyTransformer(ForecastModel):
    """Encoder-only Transformer for multi-step energy forecasting.

    Architecture:
        Input projection:   Linear(n_features → d_model=64)
        Positional encoding: Learnable (max_seq_len × d_model) — 10.7K params for seq=168
        Encoder:            2 × TransformerEncoderLayer(d_model=64, nhead=4, dim_ff=256)
        Pooling:            Mean over sequence dimension → (batch, d_model)
        Head:               Linear(d_model → output_horizon)
        Output:             (batch, output_horizon=24)

    Encoder-only design: output horizon is a fixed vector, not auto-regressive.
    Decoder cross-attention would double VRAM with no benefit for this task.

    Peak VRAM with AMP (batch=64, seq=168): ~425 MB.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 168,
        output_horizon: int = 24,
    ) -> None:
        super().__init__()

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN: more stable training
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.head = nn.Linear(d_model, output_horizon)

    @property
    def model_name(self) -> str:
        return "EnergyTransformer"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, seq_len)

        x = self.input_proj(x) + self.pos_embedding(positions)  # (batch, seq_len, d_model)
        x = self.encoder(x)                                       # (batch, seq_len, d_model)
        x = x.mean(dim=1)                                         # (batch, d_model)
        return self.head(x)                                        # (batch, output_horizon)
