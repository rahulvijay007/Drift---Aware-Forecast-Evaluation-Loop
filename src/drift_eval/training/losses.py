import torch
import torch.nn as nn


class HuberLossWrapper(nn.Module):
    """HuberLoss (smooth L1) wrapper — robust to outliers vs pure MSE.

    delta=1.0 means the boundary between the L2 and L1 regimes is at
    residual=1.0 (in scaled units, since inputs are MinMax scaled to [0,1]).
    """

    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        self._loss = nn.HuberLoss(delta=delta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._loss(pred, target)


def mape_monitor(
    pred: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """MAPE as a non-differentiable monitor metric (not used as training loss)."""
    return (torch.abs(pred - target) / torch.clamp(torch.abs(target), min=epsilon)).mean() * 100
