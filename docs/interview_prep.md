# Interview Prep — Drift-Aware Forecast Evaluation Loop

---

## 1-Minute Verbal Script (Project Walkthrough)

> Practice until this feels natural. Target: 60–90 seconds.

---

**"I built a complete time-series forecasting pipeline for energy consumption data — not just the model, but the full production lifecycle.**

**The problem I was solving is that energy consumption drifts over time — seasonality shifts, industrial loads change, weather creates anomalies. A model trained on last year's data will silently degrade without any monitoring.**

**So I built the system in six stages: ingest the raw hourly grid data and normalise it to UTC, engineer lag features and cyclical time encodings that capture weekly and diurnal patterns, train both an LSTM and a Transformer and log everything to MLflow, expose predictions through a Flask REST API that loads the model once at startup, and then run two monitoring loops — a daily PSI drift check that flags when input feature distributions shift away from training, and a weekly evaluation that computes RMSE, MAE, and MAPE on recent actuals to detect performance degradation.**

**The key design decision was making drift visible rather than just training and deploying. When the PSI score for any feature crosses 0.2, the system flags it. When MAPE rises for three consecutive weeks, it tags the MLflow run to recommend retraining.**

**The system runs on an RTX 4050 with 6 GB VRAM, so I used AMP mixed precision and gradient accumulation to keep peak VRAM under 500 MB even during training."**

---

## Possible Interview Questions and Answers

---

### PROJECT OVERVIEW

---

**Q: Walk me through the project at a high level.**

A: It's a six-stage ML pipeline for energy forecasting. Ingestion normalises raw CSV data to UTC and validates physical plausibility. Preprocessing imputes gaps and scales the target. Feature engineering adds lag features, rolling stats, and cyclical time encodings. Training runs LSTM and Transformer models with full MLflow logging. A Flask API serves 24-step ahead predictions. And a monitoring loop runs daily PSI drift checks and weekly MAPE evaluations to know when the model needs retraining. The goal was to make the full lifecycle explicit — not just "train and deploy" but "monitor and know when to retrain."

---

**Q: Why did you build this specific project?**

A: Energy forecasting is a well-understood problem, but most tutorials stop at training accuracy. The interesting engineering problem is what happens after deployment — consumption patterns shift seasonally, industrial loads change, and extreme weather creates anomalies. I wanted to build something that makes model degradation observable before it becomes a problem, which is the gap between a "working model" and a "production-ready system."

---

**Q: What was the most challenging part?**

A: The drift detection design. PSI sounds simple — compare distributions — but the binning strategy matters. I initially used equal-width bins, but energy data is right-skewed (rare high-demand peaks), which meant most observations landed in the lower bins and any shift in the upper tail produced unstable PSI values. Switching to quantile-based bins — where the bins are defined by the deciles of the training distribution — gave stable, comparable PSI scores across all features.

---

### DATA & FEATURES

---

**Q: What data did you use?**

A: AEP Hourly Energy Consumption from the PJM North America grid dataset — about 121,000 hourly readings from 2004 to 2018, in megawatts. I chose it over the UCI Household dataset because AEP has 14 years of grid-scale data with strong weekly and seasonal patterns, which makes lag-168 features (same hour last week) highly predictive.

---

**Q: What features did you engineer and why?**

A: Four categories. **Lag features** at 1, 24, 48, and 168 hours — these give the model direct access to "what was the load at the same time yesterday, two days ago, and last week." **Rolling statistics** — 7-day rolling mean and 30-day rolling standard deviation — capture the recent average load level and volatility regime. **Cyclical encodings** for hour-of-day, day-of-week, and month-of-year as sine/cosine pairs — this ensures that hour 23 and hour 0 are numerically adjacent, not at opposite ends of a linear scale. And a **US Federal holiday flag** from the `holidays` library, since holidays dramatically shift consumption patterns.

---

**Q: Why use sin/cos encoding instead of just the raw hour number?**

A: If you give the model the raw hour number, hour 0 and hour 23 look very different — they're 23 apart. But they're actually one step apart in real time. The cyclical encoding maps each hour to a point on a unit circle using `sin(2π × hour / 24)` and `cos(2π × hour / 24)`. Hour 0 and hour 23 end up as adjacent points on that circle, so the model can learn their similarity. The same logic applies to day-of-week and month-of-year.

---

**Q: How did you handle missing data?**

A: Two-tier approach based on gap length. Short gaps — up to 6 hours — are filled with time-based linear interpolation, which is appropriate for a smooth physical signal like power consumption. Long gaps — longer than 48 hours — are left as NaN and flagged with a boolean column `MW_long_gap_flag`. Those flagged rows are excluded from training via `dropna()`. The threshold values are configurable in Settings. I also handled DST transitions in the PJM Eastern timezone data — spring-forward creates a 1-hour gap and fall-back creates a duplicate timestamp, both of which need to be caught before interpolation.

---

**Q: Why did you only fit the scaler on the training split?**

A: Data leakage prevention. If you fit the MinMaxScaler on the full dataset before splitting, the scaler has seen the minimum and maximum values from the test set. That information leaks forward into the training process — the model effectively "knows" the future range of values. Fitting only on the training split means the val and test sets might contain values slightly outside `[0, 1]` after scaling, but that's correct — it reflects genuine uncertainty about future values.

---

**Q: Why no shuffling in the train/val/test split?**

A: Lag features. If I shuffle and take a random 70% for training, some training samples will have a `MW_lag_168` value that comes from a row in the test set — that's future data leaking into training. The split must be purely temporal: first 70% of time for training, next 15% for validation, last 15% for testing.

---

### MODELS

---

**Q: Why did you implement both LSTM and Transformer?**

A: To compare them on the same task and data. They have complementary strengths. The LSTM was more stable on high-variance segments — it handles the temporal persistence well because the recurrent hidden state acts as a running memory. The Transformer was better at capturing sudden pattern shifts — the attention mechanism can directly connect any two positions in the 168-step window without the gradient having to flow through intermediate steps. In aggregate metrics they performed similarly, but the LSTM was the safer production choice for stability.

---

**Q: Explain the LSTM architecture.**

A: Input is a batch of 168-step sequences, each step having around 35 features. It goes through a 2-layer stacked LSTM with hidden size 128 and 0.2 dropout between layers. Rather than using the full sequence output, I take the final hidden state `h_n[-1]` — the last layer's final hidden state, which is the LSTM's compressed representation of the entire input window. That 128-dimensional vector goes through a linear layer to produce the 24-step forecast.

---

**Q: Why encoder-only Transformer instead of encoder-decoder?**

A: The output is a fixed-length 24-step vector, not an auto-regressive sequence. An encoder-decoder architecture is designed for cases where you generate tokens one at a time, each depending on the previous one — translation, text generation, that kind of thing. Here I just need "given 168 steps, predict the next 24 simultaneously." Encoder-only with mean pooling over the sequence and a linear head achieves that with half the VRAM of a full encoder-decoder.

---

**Q: What is AMP and why did you use it?**

A: AMP stands for Automatic Mixed Precision. During the forward pass and loss computation, PyTorch uses 16-bit floating point (fp16) instead of 32-bit (fp32). This roughly halves the memory used by activations — the large intermediate tensors created during forward propagation. Gradients are still computed and accumulated in fp32 to maintain numerical stability for the weight updates. On the RTX 4050 with 6 GB VRAM, this was necessary to keep peak usage well under the hardware ceiling. I used `torch.autocast` with `GradScaler` — the scaler handles the gradient scaling needed to prevent fp16 underflow during backprop.

---

**Q: What is gradient accumulation and why did you use it?**

A: Gradient accumulation lets you simulate a larger effective batch size without using more VRAM. Instead of computing gradients and updating weights every batch, you accumulate gradients over N batches and only call the optimizer step once. With `grad_accumulation_steps=2` and `batch_size=64`, the effective batch is 128 in terms of gradient quality, but peak VRAM stays at the `batch_size=64` level because you never have two batches in memory simultaneously.

---

**Q: How did you keep the Transformer within the 6 GB VRAM budget?**

A: Three decisions. First, keeping `d_model=64` — the self-attention cost scales as `O(seq² × d_model)`, so `168² × 64` per layer per batch. Doubling to `d_model=128` would double attention memory. Second, AMP halves activation memory. Third, encoder-only removes the decoder's cross-attention entirely. At batch size 64, peak VRAM for the Transformer is around 425 MB — well within the ~5,800 MB effective budget after OS and display reserve.

---

### DRIFT DETECTION

---

**Q: What is PSI and how does it work?**

A: PSI is Population Stability Index. The formula is the sum over bins of `(actual_fraction - expected_fraction) × log(actual_fraction / expected_fraction)`. You take the training distribution as the baseline "expected" and the current window as "actual," divide both into the same bins, compute that sum, and get a single number. Below 0.1 means no meaningful shift, 0.1 to 0.2 is moderate drift worth monitoring, above 0.2 is significant drift that warrants investigation. It's widely used in credit risk scoring — I applied it to ML feature monitoring.

---

**Q: Why quantile-based bins for PSI?**

A: Equal-width bins fail on skewed distributions. Power consumption data has a right skew — most hours are in the 10,000–18,000 MW range, but rare peak hours can hit 26,000. Equal-width bins from 10,000 to 26,000 would put 80% of observations in the first two bins and have almost empty upper bins. Any shift in the tail would involve dividing near-zero fractions inside a logarithm — numerically unstable and meaningless PSI values. Quantile bins guarantee each bin has equal expected frequency from the training data, making PSI values numerically stable and directly comparable across features.

---

**Q: What is OOD detection and how is it different from PSI?**

A: OOD stands for Out-of-Distribution. PSI is a population-level check — you compare the distribution of many recent observations against training. OOD is an instance-level check — for each individual prediction request, you check whether the specific input values fall outside the training envelope. I fit 1st and 99th percentile bounds for each feature on the training data. If any feature in the current observation is outside those bounds, it's flagged `true` in the API response. This is surfaced per-request so the caller knows "this specific prediction is extrapolating beyond what the model was trained on."

---

**Q: How does the weekly evaluation loop trigger a retraining signal?**

A: Every Monday, the evaluation loop computes MAPE on the most recent week's actuals versus predictions and logs it to MLflow. The system maintains a list of the last 3 weekly MAPE values. If all 3 show a monotonically rising trend — week 1 MAPE < week 2 MAPE < week 3 MAPE — the system logs a warning and adds an MLflow tag `retraining_recommended=True`. A single bad week doesn't trigger it — the filter requires 3 consecutive rising weeks to distinguish a real degradation trend from normal variance.

---

### SERVING

---

**Q: How does the Flask API work?**

A: The API uses a `ModelLoader` singleton — a class with a single instance shared across all requests. At server startup, `ModelLoader.initialize()` loads the production model from MLflow, the MinMaxScaler from disk, the OOD detector bounds, and the feature column list. For every `/predict` request, Pydantic validates the input JSON (at least 168 observations required), the feature pipeline transforms the raw observations, the last 168 rows become the model input tensor, inference runs in `torch.no_grad()` with AMP, the output is inverse-transformed back to MW, and the response includes the forecast, inference latency, OOD flags, and latest drift status.

---

**Q: Why load the model once at startup instead of on every request?**

A: Latency. Loading a PyTorch model from disk involves reading the state dict, deserializing weights, and allocating CUDA memory. For even a small model that's 200–400 milliseconds per request. By loading once at startup and reusing the same model object, inference time is in the 2–10ms range. The trade-off is that if you update the model in the registry, you need to restart the server — but that's acceptable and expected for model deployments.

---

**Q: Why Flask instead of FastAPI?**

A: PyTorch inference is fundamentally synchronous — `model(x)` blocks the thread until the GPU computation finishes. FastAPI's value is in handling many concurrent I/O-bound requests with async/await. But PyTorch doesn't expose async APIs, so wrapping it in `async def` would just run the blocking call on an async executor anyway, adding complexity without benefit. Flask's synchronous model is simpler, easier to debug, and perfectly adequate for a single-model evaluation server where you're not expecting thousands of concurrent requests.

---

### MLFLOW

---

**Q: How did you use MLflow?**

A: Three things. **Experiment tracking** — every training run logs parameters (architecture, window size, learning rate, feature count), per-epoch metrics (train and val loss), and summary metrics (best val loss, total epochs). **Model registry** — after training, the best model is registered by name (`EnergyLSTM` or `EnergyTransformer`) with a version number and promoted to the Production stage. The serving API loads by `models:/EnergyLSTM/Production`, so updating the production model is a registry stage change, not a code change. **Evaluation tagging** — weekly evaluation runs are tagged with `evaluation_week` and optionally `retraining_recommended=True`, making the evaluation history searchable and auditable in the MLflow UI.

---

**Q: Why SQLite as the MLflow backend instead of PostgreSQL?**

A: Simplicity. For a solo portfolio project, PostgreSQL would add an external service dependency — spinning up a database, managing connections, handling authentication. SQLite stores everything in a single file (`mlruns.db`) in the project root. MLflow's SQLite backend handles all tracking and model registry operations without any external infrastructure. If this were a team project with concurrent training runs, I'd switch to PostgreSQL to avoid SQLite's single-writer limitation.

---

### METRICS

---

**Q: You mentioned RMSE, MAE, and MAPE — when would you use each?**

A: Each captures a different failure mode. **RMSE** penalises large errors heavily (squared residuals), so it's sensitive to occasional bad predictions — relevant when peak demand errors are costly. **MAE** treats all errors equally regardless of size — better for understanding typical day-to-day accuracy. **MAPE** expresses error as a percentage of actuals, making it comparable across different demand levels — useful when a 300 MW error means something very different in a 10,000 MW period versus a 25,000 MW peak. I use **sMAPE** as a secondary metric because MAPE is asymmetric and undefined when actuals are zero; sMAPE uses the average of actual and predicted in the denominator, making it symmetric and bounded at 200%.

---

### DESIGN DECISIONS

---

**Q: What would you change or improve if you continued this project?**

A: Three things. First, add temperature as an exogenous feature — the architecture already supports it in the API schema, but the PJM CSV doesn't include temperature. A weather API integration would meaningfully improve summer peak forecasting. Second, replace the scheduled drift check with a streaming version that evaluates each incoming observation in real time rather than batching by day. Third, implement automatic retraining — right now the system signals "retrain now" but a human has to run `scripts/train.py`. A proper production system would trigger a retraining job automatically and only promote the new model if it improves on the holdout metrics.

---

**Q: How would you scale this to handle multiple energy regions?**

A: The pipeline is parameterised — the region is just the input CSV file. To run multiple regions simultaneously, I'd containerise each region's pipeline with Docker and orchestrate them with something like Kubernetes or AWS Batch. The MLflow model registry already supports multiple registered models (`EnergyLSTM_AEP`, `EnergyLSTM_DOM`, etc.), and the Flask API could accept a `region` parameter to route to the correct model. The main shared infrastructure would be the MLflow server and the drift report storage, which are already decoupled from the model code.

---

## Key Code Snippets — Simplified Explanations

> These are the functions most likely to be shown or asked about. Each has the actual code and a plain-English explanation underneath.

---

### 1. Cyclical Encoding

```python
# src/drift_eval/features/cyclical.py

import numpy as np

def add_cyclical_features(df):
    # Hour of day: period = 24
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    # Day of week: period = 7
    df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    # Month of year: period = 12
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)

    return df
```

**What it does:** Maps each time value to a point on a unit circle. The sin and cos together encode position on the circle. Hour 0 and hour 23 are adjacent on the circle (sin≈0, cos≈1 for both), so the model learns their closeness. Without this, the model would think 11pm and midnight are far apart.

**Why two values (sin AND cos)?** One value alone is ambiguous — sin(0°) and sin(180°) are both 0, so you can't tell which position you're at. Together, (sin, cos) uniquely identifies every point on the circle.

---

### 2. PSI Computation

```python
# src/drift_eval/drift/psi.py

import numpy as np

def compute_psi(expected, actual, buckets=10):
    # Step 1: Create bins from training distribution quantiles
    breakpoints = np.nanquantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)  # remove duplicates

    # Step 2: Count how many values fall in each bin
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _   = np.histogram(actual,   bins=breakpoints)

    # Step 3: Convert to fractions, floor to avoid log(0)
    expected_pct = np.maximum(expected_counts / expected_counts.sum(), 1e-4)
    actual_pct   = np.maximum(actual_counts   / actual_counts.sum(),   1e-4)

    # Step 4: PSI formula
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)
```

**What it does:** Measures how much the current distribution has shifted from training.
- 0 → identical distributions
- < 0.1 → no meaningful shift (GREEN)
- 0.1–0.2 → some shift, monitor (YELLOW)
- \> 0.2 → significant drift, investigate (RED)

**Why `np.nanquantile`?** The bins are defined by the *training* distribution, not equal-width. This handles skewed data correctly — equal-width bins would put 80% of energy values in the lowest 2 bins.

**Why floor at `1e-4`?** The formula has `log(actual / expected)`. If either fraction is 0, that's log(0) = −∞. The floor prevents this without meaningfully changing the PSI value.

---

### 3. LSTM Forward Pass

```python
# src/drift_eval/models/lstm.py

import torch.nn as nn

class EnergyLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=128, num_layers=2, output_horizon=24):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.head = nn.Linear(hidden_size, output_horizon)

    def forward(self, x):
        # x shape:  (batch, 168, n_features)
        _, (h_n, _) = self.lstm(x)
        # h_n shape: (num_layers, batch, hidden_size)
        # Take only the LAST layer's final hidden state
        out = self.head(h_n[-1])
        # out shape: (batch, 24)
        return out
```

**What it does:** Takes 168 hours of features → outputs 24 hours of predictions.

**Why `h_n[-1]` and not the full sequence output?** The full output would be `(batch, 168, 128)` — a vector for every time step. We only need the final summary of the whole sequence. `h_n[-1]` is the last layer's final hidden state — it's the LSTM's compressed representation of everything it saw in those 168 steps. Smaller, cleaner, and exactly what we need.

**What is `batch_first=True`?** By default PyTorch LSTM expects `(seq, batch, features)`. With `batch_first=True` it expects `(batch, seq, features)`, which is more intuitive.

---

### 4. Transformer Forward Pass

```python
# src/drift_eval/models/transformer.py

import torch
import torch.nn as nn

class EnergyTransformer(nn.Module):
    def __init__(self, n_features, d_model=64, nhead=4, output_horizon=24, max_seq_len=168):
        super().__init__()
        self.input_proj    = nn.Linear(n_features, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)  # learnable

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=256, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head    = nn.Linear(d_model, output_horizon)

    def forward(self, x):
        # x: (batch, 168, n_features)
        seq_len   = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)

        x = self.input_proj(x) + self.pos_embedding(positions)  # add position info
        x = self.encoder(x)    # self-attention over all 168 steps
        x = x.mean(dim=1)      # average over the sequence → (batch, 64)
        return self.head(x)    # → (batch, 24)
```

**What it does:** Same input/output as LSTM, but uses attention instead of recurrence.

**What is `pos_embedding`?** Unlike recurrence (LSTM processes step 1, then 2, then 3...), Transformers process all positions at once. They have no built-in sense of order, so we add a position embedding to tell the model "this is step 1, this is step 2..."

**Why learnable instead of fixed sinusoidal PE?** Fixed sinusoidal PE was designed for NLP. Energy data has strong periodicities at 24 and 168 steps. Learnable PE lets the model discover the most useful positional representations from the data itself.

**Why `mean(dim=1)` (mean pooling)?** After encoding, we have `(batch, 168, 64)` — a vector for each time step. We need to collapse this to `(batch, 64)` for the linear head. Mean pooling is simple and effective. It treats all positions equally, which makes sense since we want a summary of the whole window.

---

### 5. Training with AMP (Simplified)

```python
# src/drift_eval/training/trainer.py (simplified)

from torch.cuda.amp import GradScaler
import torch

scaler = GradScaler()  # handles fp16 gradient scaling

for x, y in train_loader:
    x, y = x.to(device), y.to(device)

    # Forward pass in fp16 (half the memory of fp32)
    with torch.autocast(device_type="cuda"):
        pred = model(x)
        loss = loss_fn(pred, y) / grad_accumulation_steps

    # Backward pass — scaler prevents fp16 underflow
    scaler.scale(loss).backward()

    if step % grad_accumulation_steps == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

**What AMP does:**
- `autocast`: runs the forward pass in fp16 → activations use half the VRAM
- `GradScaler`: multiplies the loss by a large scale factor before backward (prevents very small fp16 gradients from becoming zero), then divides before the optimizer step

**What gradient accumulation does:**
- `loss / grad_accumulation_steps`: divide the loss so gradients accumulate correctly
- Only call `optimizer.step()` every N batches
- Effect: same gradient quality as batch_size × N, but peak VRAM is only batch_size

**What gradient clipping does:**
- `clip_grad_norm_(..., max_norm=1.0)`: if the gradient vector is longer than 1.0, scale it down
- Prevents exploding gradients, especially important in LSTMs

---

### 6. The /predict Endpoint (Simplified)

```python
# src/drift_eval/serving/routes.py (simplified)

from flask import Blueprint, request, jsonify
from pydantic import ValidationError

api = Blueprint("api", __name__)

@api.route("/predict", methods=["POST"])
def predict():
    loader = current_app.config["MODEL_LOADER"]

    # Step 1: Validate input (Pydantic enforces >= 168 observations)
    try:
        req = PredictRequest.model_validate(request.get_json())
    except ValidationError as exc:
        return jsonify({"error": exc.errors()}), 422

    # Step 2: Run inference via the singleton ModelLoader
    result = loader.predict([o.model_dump() for o in req.observations])

    return jsonify(result), 200
```

```python
# Inside ModelLoader.predict() (simplified)

def predict(self, observations):
    df = pd.DataFrame(observations)
    df["MW"] = self.scaler.transform(df["MW"])     # scale MW to [0,1]
    df_features = self.feature_pipeline.transform(df)  # add lags, cyclical, etc.

    x = torch.from_numpy(df_features[-168:].values).unsqueeze(0)  # (1, 168, 35)

    with torch.no_grad():
        y_scaled = self.model(x).numpy().squeeze()  # (24,)

    y_mw = self.scaler.inverse_transform(y_scaled)  # back to MW

    return {
        "forecast_mw": y_mw.tolist(),
        "inference_latency_ms": ...,
        "ood_flags": self.ood_detector.detect(df_features.iloc[-1]),
        "drift_status": "GREEN"   # from latest drift report on disk
    }
```

**Flow in plain English:**
1. User sends JSON with 170 hourly observations
2. Pydantic checks "at least 168?" — if not, return 422
3. Scale MW column using training-fitted scaler
4. Run feature pipeline (add lags, rolling stats, sin/cos encodings)
5. Take last 168 rows as model input
6. Run model forward pass (no gradients needed → faster and less memory)
7. Inverse-transform output back to MW scale
8. Check if last input row's features are outside training bounds (OOD)
9. Return all of this in a single JSON response

---

### 7. Lag Features

```python
# src/drift_eval/features/lag_features.py

def add_lag_features(df, lags=[1, 24, 48, 168]):
    for lag in lags:
        df[f"MW_lag_{lag}"] = df["MW"].shift(lag)
    return df
```

**What `.shift(n)` does:** Moves the column down by n rows. So `MW_lag_1` at time T is the value of `MW` at time T-1. This gives the model direct access to "what was the load 1 hour ago, 24 hours ago, 48 hours ago, and 168 hours ago (same time last week)."

**Why does this cause NaN?** The first 168 rows of `MW_lag_168` will be NaN because there's no "168 hours before the start of the dataset." These rows are dropped by `dropna()` in the pipeline.

---

### 8. OOD Detection

```python
# src/drift_eval/drift/ood_detector.py (simplified)

class OODDetector:
    def fit(self, df):
        # Store 1st and 99th percentile for each feature
        for col in df.columns:
            self.bounds[col] = (
                df[col].quantile(0.01),  # lower bound
                df[col].quantile(0.99)   # upper bound
            )

    def detect(self, row):
        # Check each feature against its training bounds
        flags = {}
        for col, (low, high) in self.bounds.items():
            flags[col] = bool(row[col] < low or row[col] > high)
        return flags  # e.g. {"MW": False, "MW_lag_168": True, ...}
```

**What it does:** During training, stores the "normal range" for each feature as `[1st percentile, 99th percentile]`. At inference time, checks if the current observation falls outside that range. If it does, the feature is flagged as OOD in the response.

**Why 1st/99th instead of min/max?** Min and max are sensitive to outliers — one bad data point would make the bounds too wide. The 1st and 99th percentile is robust: it captures 98% of normal values and ignores extreme outliers from training data.

---

## Quick Reference — Numbers to Know

| Parameter | Value | Why |
|---|---|---|
| Input window | 168 hours | 7 days — captures one full weekly cycle |
| Output horizon | 24 hours | One day ahead forecast |
| LSTM hidden size | 128 | Balances capacity vs VRAM |
| LSTM layers | 2 | Adds depth without exploding params |
| Transformer d_model | 64 | Safe ceiling for 6 GB VRAM (attention scales as seq²×d_model) |
| Transformer heads | 4 | d_model/heads = 16 dim per head — standard |
| Training split | 70/15/15 | Industry standard for temporal splits |
| PSI RED threshold | 0.2 | Industry-standard drift threshold |
| MAPE trend window | 3 weeks | Avoids false alarms from single bad weeks |
| Batch size | 64 | Safe for both models at fp16 on 6 GB VRAM |
| Early stopping patience | 7 epochs | Allows brief plateaus without premature stopping |
| Gap interpolation limit | 6 hours | Short enough that linear interpolation is physically valid |
