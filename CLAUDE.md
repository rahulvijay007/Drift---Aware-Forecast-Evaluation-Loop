# CLAUDE.md — Drift-Aware Forecast Evaluation Loop

## Project Essentials

**Language:** Python 3.11
**Package:** `src/drift_eval` (editable install via `pip install -e .`)
**Venv:** `.\venv\Scripts\Activate.ps1` (PowerShell) or `./venv/bin/activate` (bash)

## Hardware Constraints

- **GPU:** NVIDIA RTX 4050 Laptop (6 GB VRAM, ~5800 MiB effective)
- **RAM:** 16 GB
- **PyTorch:** Must use `torch+cu124` wheels (not CPU-only). Verify: `torch.cuda.is_available() == True`
- When suggesting model changes, always verify VRAM stays under ~2 GB peak to leave headroom for display + OS

## Running the Project

```powershell
# Full pipeline
python scripts/ingest.py --input data/raw/AEP_hourly.csv
python scripts/preprocess.py
python scripts/train.py --model lstm --promote
python scripts/evaluate.py
python scripts/serve.py --port 5000
python scripts/check_drift.py --date 2018-01-15 --mode daily

# Tests
pytest tests/unit tests/integration -v
pytest tests/e2e --run-e2e -v  # needs trained model in MLflow
```

## Module Map

| Directory | Responsibility |
|---|---|
| `src/drift_eval/config/` | `Settings` (Pydantic BaseSettings), constants |
| `src/drift_eval/ingestion/` | CSV load, UTC normalise, gap detect, physical validate |
| `src/drift_eval/preprocessing/` | Impute, resample, MinMax scale |
| `src/drift_eval/features/` | Lags, rolling stats, cyclical, holiday, `FeaturePipeline` |
| `src/drift_eval/models/` | `EnergyLSTM`, `EnergyTransformer`, MLflow registry |
| `src/drift_eval/training/` | `TimeSeriesDataset`, `Trainer` (AMP), callbacks |
| `src/drift_eval/evaluation/` | RMSE/MAE/MAPE, `WeeklyEvaluator` |
| `src/drift_eval/drift/` | PSI, OOD bounds, `DriftMonitor` |
| `src/drift_eval/serving/` | Flask `create_app`, routes, Pydantic schemas, `ModelLoader` |

## Critical Design Decisions (Do Not Change Without Good Reason)

1. **Scaler fitted on train split only** — leaks future if fitted on full data
2. **No data shuffling in train/val/test split** — temporal order must be preserved
3. **PSI bins are quantile-based** — energy data is right-skewed; equal-width bins give misleading PSI
4. **ModelLoader is a singleton** — loading on every request adds ~200ms latency
5. **AMP enabled for CUDA only** — `autocast(device_type=device.type)` checks before enabling
6. **Lag-168 (one week) drives the warmup** — `dropna()` removes first 168 rows; this is intentional
7. **Flask not FastAPI** — PyTorch inference is synchronous; async adds complexity without benefit

## Data Files

```
data/raw/AEP_hourly.csv            ← user must download from Kaggle (gitignored)
data/interim/pjm_hourly_clean.parquet   ← from scripts/ingest.py (gitignored)
data/processed/features_hourly.parquet  ← from scripts/preprocess.py (gitignored)
data/processed/scaler.pkl               ← MinMaxScaler (gitignored)
data/processed/feature_columns.json     ← column order for inference (gitignored)
data/processed/ood_detector.json        ← per-feature [q1, q99] bounds (gitignored)
data/baselines/feature_baselines.parquet ← training distribution (VERSIONED)
data/baselines/drift_reports/           ← daily PSI reports (VERSIONED)
```

## Common Tasks

**Add a new feature:** Add it in `features/` (following the pattern of `lag_features.py`), call it in `features/pipeline.py:FeaturePipeline._apply_all()`, re-run `scripts/preprocess.py` to regenerate `features_hourly.parquet` and `feature_columns.json`.

**Change model hyperparameters:** Edit `src/drift_eval/config/settings.py`. All hyperparameters are in `Settings` and can be overridden via `.env`.

**Add a new API endpoint:** Add a route in `src/drift_eval/serving/routes.py` (Flask Blueprint `api`).

**Run a specific test file:**
```powershell
pytest tests/unit/test_psi.py -v
```

## Testing

- Unit tests run on CPU — do not require GPU or MLflow
- Integration tests use `tmp_path` fixtures for MLflow — isolated per run
- E2E tests require `--run-e2e` flag; generates synthetic data, no download needed
- Do NOT use `pytest tests/` without specifying a subdirectory — e2e tests will be skipped by default anyway, but be explicit
