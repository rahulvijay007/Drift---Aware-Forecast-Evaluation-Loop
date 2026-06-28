from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import structlog

from drift_eval.training.callbacks import EarlyStopping, MLflowCallback
from drift_eval.training.losses import HuberLossWrapper

log = structlog.get_logger(__name__)


@dataclass
class TrainingHistory:
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    total_epochs: int = 0


class Trainer:
    """Training loop with AMP mixed precision, gradient accumulation, and early stopping.

    AMP (autocast + GradScaler) halves activation VRAM by running the forward
    pass in fp16 while keeping fp32 master weights for stable gradient updates.
    Gradient accumulation over ``grad_accumulation_steps`` steps gives the
    effective gradient quality of a 2× larger batch without extra VRAM.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 50,
        early_stopping_patience: int = 7,
        grad_clip_norm: float = 1.0,
        grad_accumulation_steps: int = 2,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.max_epochs = max_epochs
        self.grad_clip_norm = grad_clip_norm
        self.grad_accumulation_steps = grad_accumulation_steps

        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max_epochs)
        self.loss_fn = HuberLossWrapper(delta=1.0)
        self.early_stopping = EarlyStopping(patience=early_stopping_patience)
        self.mlflow_cb = MLflowCallback()
        self.scaler = GradScaler(enabled=device.type == "cuda")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        history = TrainingHistory()

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss = self._val_epoch(val_loader)

            self.scheduler.step()
            self.mlflow_cb.on_epoch_end(epoch, train_loss, val_loss)

            history.train_losses.append(train_loss)
            history.val_losses.append(val_loss)
            history.total_epochs = epoch

            if val_loss < history.best_val_loss:
                history.best_val_loss = val_loss
                history.best_epoch = epoch

            log.info(
                "epoch",
                epoch=epoch,
                train_loss=round(train_loss, 6),
                val_loss=round(val_loss, 6),
            )

            if self.early_stopping(val_loss):
                log.info("early stopping", epoch=epoch)
                break

        self.mlflow_cb.on_training_end(
            best_val_loss=history.best_val_loss,
            total_epochs=history.total_epochs,
            params=self._get_params(),
        )

        return history

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()

        for step, (x, y) in enumerate(loader):
            x, y = x.to(self.device), y.to(self.device)

            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                pred = self.model(x)
                loss = self.loss_fn(pred, y) / self.grad_accumulation_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.grad_accumulation_steps

        return total_loss / len(loader)

    def _val_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                    pred = self.model(x)
                    loss = self.loss_fn(pred, y)
                total_loss += loss.item()

        return total_loss / len(loader)

    def save_checkpoint(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    def _get_params(self) -> dict:
        return {
            "model_name": getattr(self.model, "model_name", type(self.model).__name__),
            "n_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping.patience,
            "grad_accumulation_steps": self.grad_accumulation_steps,
            "device": str(self.device),
        }
