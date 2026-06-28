# MLflow Setup and Usage

## Backend

SQLite backend (`mlruns.db` in the project root). No external database required.

Start the UI server:
```powershell
# From project root, with venv active
mlflow server \
    --backend-store-uri sqlite:///mlruns.db \
    --default-artifact-root ./mlartifacts \
    --port 5001
# UI: http://localhost:5001
```

## Experiment Structure

All runs live in the experiment `drift_aware_forecast` (configurable via `MLFLOW_EXPERIMENT_NAME` in `.env`).

### Training Runs

Logged parameters per run:
```
architecture        = "lstm" | "transformer"
n_features          = 35
input_window        = 168
output_horizon      = 24
batch_size          = 64
learning_rate       = 0.001
n_parameters        = 1_480_024   (example for LSTM)
device              = "cuda:0"
max_epochs          = 50
early_stopping_patience = 7
grad_accumulation_steps = 2
```

Logged metrics per epoch:
```
train_loss    (step = epoch number)
val_loss      (step = epoch number)
```

Logged at end of training:
```
best_val_loss
total_epochs_trained
```

Tags:
```
architecture  = "lstm" | "transformer"
```

### Evaluation Runs

Tagged with `evaluation_week` and optionally `retraining_recommended`:
```
eval_rmse     = 342.5   (MW)
eval_mae      = 251.3   (MW)
eval_mape     = 2.87    (%)

tags:
  evaluation_week       = "2018-W03"
  retraining_recommended = "True"   (only if MAPE trend rising)
```

## Model Registry

Models are registered by name: `EnergyLSTM` and `EnergyTransformer`.

```powershell
# Promote a version to Production after verifying evaluation metrics
python -c "
import mlflow
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name='EnergyLSTM',
    version=1,
    stage='Production',
    archive_existing_versions=True   # previous Production → Archived
)
"
```

Or use `scripts/train.py --promote` to auto-promote immediately after training.

## Loading from Registry

```python
import mlflow.pytorch
model = mlflow.pytorch.load_model("models:/EnergyLSTM/Production")
```

The serving layer calls `load_model_from_mlflow(model_name, stage="Production")` at startup and caches the loaded model for the lifetime of the Flask process.

## Comparing Runs in the UI

1. Open http://localhost:5001
2. Select `drift_aware_forecast` experiment
3. Filter by `architecture = lstm` vs `architecture = transformer`
4. Compare `best_val_loss`, `eval_mape` across runs
5. The Artifacts tab shows the saved `model/` directory (PyTorch state dict + conda env + MLmodel spec)
