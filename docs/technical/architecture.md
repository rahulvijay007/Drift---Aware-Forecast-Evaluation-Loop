# System Architecture

## Overview

The system is structured as six sequential stages connected by file artifacts. Each stage is independently runnable via a CLI script.

```
Raw CSV
  └─► [Stage 1: Ingestion]          scripts/ingest.py
        UTC normalisation, gap detection, physical validation
        └─► data/interim/pjm_hourly_clean.parquet

  └─► [Stage 2: Preprocessing]       scripts/preprocess.py
        Resampling, imputation, MinMax scaling (train split only)
        ├─► data/processed/scaler.pkl
        ├─► data/processed/pjm_daily.parquet
        └─► data/processed/pjm_weekly.parquet

  └─► [Stage 3: Feature Engineering] (runs inside preprocess.py)
        Lags, rolling stats, cyclical encodings, holidays
        ├─► data/processed/features_hourly.parquet
        ├─► data/processed/feature_columns.json
        ├─► data/processed/ood_detector.json
        └─► data/baselines/feature_baselines.parquet

  └─► [Stage 4: Training]            scripts/train.py
        LSTM or Transformer, AMP + AdamW + early stopping
        └─► MLflow Model Registry (EnergyLSTM / EnergyTransformer)

  └─► [Stage 5: Serving]             scripts/serve.py
        Flask REST API, /predict, /health, /drift-status, /metrics
        └─► POST /predict → {forecast_mw[24], ood_flags, drift_status}

  └─► [Stage 6: Drift Monitoring]    scripts/check_drift.py
        Daily: PSI per feature vs training baseline
        Weekly: RMSE/MAE/MAPE vs previous period
        └─► data/baselines/drift_reports/YYYY-MM-DD.json
```

## Module Dependency Graph

```
config/ ──────────────────────────────────────────────── (no deps)
ingestion/ ──────────────────────────────────────────── imports config/
preprocessing/ ──────────────────────────────────────── imports config/
features/ ───────────────────────────────────────────── imports config/, preprocessing/
models/ ─────────────────────────────────────────────── imports config/
training/ ───────────────────────────────────────────── imports models/, features/
evaluation/ ─────────────────────────────────────────── imports preprocessing/, training/
drift/ ──────────────────────────────────────────────── imports features/, evaluation/
serving/ ────────────────────────────────────────────── imports all above
```

## Key Design Decisions

| Decision | Choice | Alternative Considered | Reason |
|---|---|---|---|
| Serving framework | Flask | FastAPI | PyTorch inference is synchronous; async wrapper adds complexity without throughput benefit |
| MLflow backend | SQLite | PostgreSQL | No external DB dependency for solo/demo project |
| Transformer type | Encoder-only | Encoder-decoder | Fixed 24-step output; decoder doubles VRAM for no benefit |
| PE type | Learnable | Sinusoidal | Energy has known periodicities; learnable PE finds optimal representations |
| PSI bins | Quantile-based | Equal-width | Energy data is right-skewed; equal-width bins produce misleading PSI |
| Training loss | HuberLoss | MSE | Robust to outlier MW spikes (storms, plant trips) |
| Mixed precision | AMP fp16 | fp32 only | Halves activation VRAM; critical for 6GB RTX 4050 |
