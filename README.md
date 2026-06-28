# Drift-Aware Forecast Evaluation Loop

Multi-resolution energy time-series forecasting with continuous drift detection and evaluation. Built to demonstrate the full production ML lifecycle — not just training, but ongoing monitoring, drift detection, and the signals needed to know when a model must be retrained.

---

## Architecture

```
Raw CSV → Ingest → Preprocess → Feature Engineer → Train → Serve → Drift Monitor
                                                              ↓           ↓
                                                         /predict    drift_reports/
                                                       (Flask API)  (JSON + MLflow)
```

Six sequential stages, each runnable independently via CLI scripts.

---

## Key Features

- **LSTM and Transformer forecasters** — 24-step ahead (hourly) from 168-step input window
- **Drift detection** — Daily PSI checks per feature; RED flag when PSI ≥ 0.2
- **Continuous evaluation** — Weekly RMSE/MAE/MAPE; rising 3-week MAPE trend triggers retraining signal
- **Flask REST API** — `/predict` returns 24-step forecast + OOD flags + drift status in a single response
- **MLflow tracking** — All training runs, parameters, metrics, and model versions logged
- **AMP mixed precision** — fp16 forward pass for RTX 4050 (6GB VRAM); peak usage ~425MB
- **Pydantic v2 validation** — Request/response schemas enforced at the API boundary

---

## Hardware Requirements

| Component | Minimum | This project tested on |
|---|---|---|
| GPU VRAM | 4 GB | RTX 4050 Laptop GPU (6 GB) |
| RAM | 8 GB | 16 GB |
| CUDA | 11.8+ | 12.4 |

CPU-only training works but is significantly slower (~4–6 hours for 50 epochs vs ~25 minutes on GPU).

---

## Quick Start

### 1. Environment

```powershell
& "C:\Users\...\Python311\python.exe" -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

### 2. PyTorch with CUDA 12.4 (RTX 4050)

```powershell
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 `
    --index-url https://download.pytorch.org/whl/cu124

# Verify
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. Project Dependencies

```powershell
pip install -r requirements.txt
pip install -e .
```

### 4. Dataset

Download `AEP_hourly.csv` from Kaggle ("Hourly Energy Consumption" by Rob Mulla) and place at `data/raw/AEP_hourly.csv`.

### 5. Configure

```powershell
copy .env.example .env   # default values work for local setup
```

### 6. Run Pipeline

```powershell
# Ingest + preprocess
python scripts/ingest.py --input data/raw/AEP_hourly.csv
python scripts/preprocess.py

# Start MLflow UI (separate terminal)
mlflow server --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlartifacts --port 5001

# Train LSTM and promote to Production
python scripts/train.py --model lstm --promote

# Evaluate on test set
python scripts/evaluate.py

# Start serving API
python scripts/serve.py --port 5000

# Daily drift check
python scripts/check_drift.py --date 2018-01-15 --mode daily

# Run tests
pytest tests/unit tests/integration -v
```

---

## Project Structure

```
src/drift_eval/
├── config/         # Settings (Pydantic BaseSettings), constants
├── ingestion/      # CSV loading, UTC normalisation, gap detection
├── preprocessing/  # Imputation, resampling, MinMax scaling
├── features/       # Lag, rolling stats, cyclical encodings, holiday flag, pipeline
├── models/         # EnergyLSTM, EnergyTransformer, MLflow registry
├── training/       # TimeSeriesDataset, Trainer (AMP), callbacks, loss
├── evaluation/     # RMSE/MAE/MAPE metrics, WeeklyEvaluator
├── drift/          # PSI computation, OOD detection, DriftMonitor
└── serving/        # Flask app, routes, Pydantic schemas, ModelLoader singleton

scripts/            # CLI entry points for each stage
tests/              # unit/, integration/, e2e/
docs/               # technical/ and non_technical/ documentation
data/
├── raw/            # Original CSV (gitignored)
├── interim/        # UTC-normalised, imputed parquet (gitignored)
├── processed/      # Scaled features, scaler, OOD bounds (gitignored)
└── baselines/      # Training distributions + drift reports (versioned)
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/predict` | 24-step forecast from ≥168 observations |
| `GET` | `/health` | Server + model status |
| `GET` | `/drift-status` | Latest daily PSI report |
| `GET` | `/metrics` | Latest weekly RMSE/MAE/MAPE from MLflow |

See `docs/technical/api.md` for full request/response schemas.

---

## Models

| Model | Params | VRAM (AMP, batch=64) | Training time (RTX 4050) |
|---|---|---|---|
| EnergyLSTM | ~1.5M | ~320 MB | ~25 min / 50 epochs |
| EnergyTransformer | ~180K | ~425 MB | ~15 min / 50 epochs |

Both models take a 168-step input window and produce a 24-step forecast.

---

## Documentation

- `docs/technical/architecture.md` — System diagram and design decisions
- `docs/technical/data_pipeline.md` — Ingestion, preprocessing, feature engineering
- `docs/technical/models.md` — LSTM and Transformer architecture details + VRAM analysis
- `docs/technical/api.md` — Full API reference with examples
- `docs/technical/drift_detection.md` — PSI formula, thresholds, OOD detection, MAPE trend
- `docs/technical/mlflow_setup.md` — MLflow backend, experiment structure, model registry
- `docs/non_technical/project_overview.md` — Problem statement and motivation
- `docs/non_technical/user_guide.md` — Step-by-step setup and usage guide

---

## Testing

```powershell
# Unit + integration (CPU, ~1–2 min)
pytest tests/unit tests/integration -v --cov=src/drift_eval --cov-report=html

# E2E smoke test (generates synthetic data, no download required)
pytest tests/e2e --run-e2e -v
```

---

## Author

Rahul Vijayaraghavan
