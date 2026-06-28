# User Guide

## Prerequisites

- Python 3.11 installed
- NVIDIA GPU with CUDA-capable driver (for fast training; CPU works but is slow)
- ~2 GB disk space for data and model artifacts
- Internet connection to download the dataset

---

## Step 1: Set Up the Environment

```powershell
# Navigate to the project folder
cd "D:\Rahul Vijayraghavan\Pojects\Solo\Drift - Aware Forecast Evaluation Loop"

# Create a Python 3.11 virtual environment
& "C:\Users\Rahul Vijayaraghavan\AppData\Local\Programs\Python\Python311\python.exe" -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip setuptools wheel
```

---

## Step 2: Install PyTorch with GPU Support

```powershell
# RTX 4050 uses CUDA 12.4
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 `
    --index-url https://download.pytorch.org/whl/cu124

# Verify GPU is recognised
python -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: GPU: True NVIDIA GeForce RTX 4050 Laptop GPU
```

---

## Step 3: Install Project Dependencies

```powershell
pip install -r requirements.txt
pip install -e .   # installs the drift_eval package in editable mode
```

---

## Step 4: Download the Dataset

1. Go to: Kaggle — "Hourly Energy Consumption" dataset by Rob Mulla
2. Download `AEP_hourly.csv`
3. Place it at: `data/raw/AEP_hourly.csv`

The file should be ~6 MB and contain about 121,000 rows.

---

## Step 5: Configure the Environment

```powershell
copy .env.example .env
# The default values work for a local setup; no changes needed
```

---

## Step 6: Run the Data Pipeline

```powershell
# Stage 1: Ingest raw CSV
python scripts/ingest.py --input data/raw/AEP_hourly.csv

# Stage 2: Preprocess and engineer features
python scripts/preprocess.py
```

This creates files in `data/interim/`, `data/processed/`, and `data/baselines/`.

---

## Step 7: Start MLflow (in a separate terminal)

```powershell
mlflow server `
    --backend-store-uri sqlite:///mlruns.db `
    --default-artifact-root ./mlartifacts `
    --port 5001
```

Open http://localhost:5001 to see the experiment tracking UI.

---

## Step 8: Train Models

```powershell
# Train the LSTM (recommended first — more stable)
python scripts/train.py --model lstm --promote
# --promote automatically moves the model to "Production" stage

# Optionally train the Transformer for comparison
python scripts/train.py --model transformer
```

Training takes 20–30 minutes on the RTX 4050 for 50 epochs. Watch the MLflow UI to see loss curves in real time.

---

## Step 9: Evaluate on the Test Set

```powershell
python scripts/evaluate.py --model EnergyLSTM --stage Production
```

Expected output:
```
Test Set Evaluation — EnergyLSTM (Production)
  RMSE:  340.2 MW
  MAE:   251.8 MW
  MAPE:  2.91%
  sMAPE: 2.87%
  N:     16234
```

---

## Step 10: Start the Prediction API

```powershell
python scripts/serve.py --port 5000
```

Test it:
```powershell
Invoke-RestMethod http://localhost:5000/health
```

---

## Step 11: Check for Drift

```powershell
# Daily PSI check for a specific date
python scripts/check_drift.py --date 2018-01-15 --mode daily

# Weekly evaluation for a specific week
python scripts/check_drift.py --date 2018-W03 --mode weekly
```

---

## Step 12: Run the Tests

```powershell
# Unit and integration tests (no GPU needed, runs in ~1–2 min)
pytest tests/unit tests/integration -v --cov=src/drift_eval --cov-report=html

# Open coverage report
start htmlcov/index.html
```

---

## Troubleshooting

**"CUDA is not available"** — Check NVIDIA driver is up to date. Run `nvidia-smi` to verify GPU is detected. Reinstall PyTorch with the correct CUDA version.

**"Model not found in MLflow registry"** — Run `scripts/train.py --promote` first, or manually promote in the MLflow UI (Models tab → EnergyLSTM → Version 1 → Stage: Production).

**"Feature columns mismatch"** — Delete `data/processed/` and re-run `scripts/preprocess.py`. This happens if preprocessing was run with different settings than training.

**Training is slow** — Check that `torch.cuda.is_available()` returns `True`. CPU training on 50 epochs takes several hours.
