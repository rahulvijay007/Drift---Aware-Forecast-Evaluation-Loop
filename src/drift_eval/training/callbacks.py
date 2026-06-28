import mlflow
import structlog

log = structlog.get_logger(__name__)


class EarlyStopping:
    """Stop training when validation loss has not improved for ``patience`` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-6) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._best_loss = float("inf")
        self._counter = 0
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self._best_loss - self.min_delta:
            self._best_loss = val_loss
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                self.should_stop = True
                log.info("EarlyStopping triggered", best_val_loss=self._best_loss)
        return self.should_stop

    @property
    def best_loss(self) -> float:
        return self._best_loss


class MLflowCallback:
    """Log per-epoch training metrics to the active MLflow run."""

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
    ) -> None:
        mlflow.log_metrics(
            {"train_loss": train_loss, "val_loss": val_loss},
            step=epoch,
        )

    def on_training_end(
        self,
        best_val_loss: float,
        total_epochs: int,
        params: dict,
    ) -> None:
        mlflow.log_params(params)
        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("total_epochs_trained", total_epochs)
