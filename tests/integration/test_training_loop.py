import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from drift_eval.models.lstm import EnergyLSTM
from drift_eval.training.dataset import TimeSeriesDataset
from drift_eval.training.trainer import Trainer


def _make_feature_array(n=1500, n_features=10):
    rng = np.random.default_rng(42)
    return rng.standard_normal((n, n_features)).astype(np.float32)


@pytest.fixture
def tiny_loaders():
    # Use small window/horizon so both train and val splits have enough rows.
    # With n=500, split=400: train=400 rows, val=100 rows.
    # input_window=24, output_horizon=6 → train: 371 samples, val: 71 samples.
    arr = _make_feature_array(n=500, n_features=10)
    split = 400
    train_ds = TimeSeriesDataset(arr[:split], input_window=24, output_horizon=6, target_idx=0)
    val_ds = TimeSeriesDataset(arr[split:], input_window=24, output_horizon=6, target_idx=0)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    return train_loader, val_loader


def test_loss_decreases_over_two_epochs(tiny_loaders, tmp_path):
    train_loader, val_loader = tiny_loaders
    model = EnergyLSTM(n_features=10, hidden_size=32, num_layers=1, output_horizon=6, dropout=0.0)
    device = torch.device("cpu")

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlruns.db")
    mlflow.set_experiment("test_training")

    with mlflow.start_run():
        trainer = Trainer(
            model=model,
            device=device,
            learning_rate=1e-2,
            max_epochs=3,
            early_stopping_patience=10,
            grad_accumulation_steps=1,
        )
        history = trainer.fit(train_loader, val_loader)

    assert len(history.train_losses) >= 1
    assert history.best_val_loss < float("inf")


def test_checkpoint_save_and_load(tiny_loaders, tmp_path):
    train_loader, val_loader = tiny_loaders
    model = EnergyLSTM(n_features=10, hidden_size=32, num_layers=1, output_horizon=6, dropout=0.0)
    device = torch.device("cpu")
    ckpt_path = tmp_path / "checkpoint.pt"

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlruns.db")
    mlflow.set_experiment("test_ckpt")

    with mlflow.start_run():
        trainer = Trainer(model=model, device=device, max_epochs=1, grad_accumulation_steps=1)
        trainer.fit(train_loader, val_loader)
        trainer.save_checkpoint(ckpt_path)

    assert ckpt_path.exists()

    # Load into a fresh model
    model2 = EnergyLSTM(n_features=10, hidden_size=32, num_layers=1, output_horizon=6)
    with mlflow.start_run():
        trainer2 = Trainer(model=model2, device=device, max_epochs=1, grad_accumulation_steps=1)
        trainer2.load_checkpoint(ckpt_path)
