# Model Architectures

## EnergyLSTM

**File:** `src/drift_eval/models/lstm.py`

```
Input:  (batch, seq_len=168, n_features~35)
         │
         ▼
LSTM:   num_layers=2, hidden_size=128, dropout=0.2
         batch_first=True
         │
         ▼ h_n[-1] = last-layer final hidden state
         │ shape: (batch, 128)
         ▼
Linear: 128 → 24
         │
         ▼
Output: (batch, 24) — 24-hour ahead forecast (scaled)
```

**Why h_n[-1] instead of the full sequence output?**
The sequence output `out` has shape `(batch, seq_len, hidden_size)` = `(batch, 168, 128)`. Using the final hidden state `h_n[-1]` is equivalent to taking `out[:, -1, :]` but more efficient, and directly represents the LSTM's compressed view of the entire 168-step input window.

**VRAM Budget (AMP fp16 forward, batch=64):**
| Component | Size |
|---|---|
| Model weights (fp32) | ~6 MB |
| fp16 model copy | ~3 MB |
| Activations (168 × 128 × 2 layers) | ~90 MB |
| Gradients + AdamW state | ~18 MB |
| CUDA allocator overhead | ~200 MB |
| **Total peak** | **~320 MB** |

## EnergyTransformer

**File:** `src/drift_eval/models/transformer.py`

```
Input:  (batch, seq_len=168, n_features~35)
         │
         ▼ Linear(n_features → d_model=64)
         │
         + Learnable positional embedding (168 × 64)
         │
         ▼
TransformerEncoderLayer × 2:
  - nhead=4, d_model=64
  - dim_feedforward=256
  - dropout=0.1
  - Pre-LN (norm_first=True): more stable than post-LN
  - batch_first=True
         │
         ▼ .mean(dim=1)  — pool over sequence → (batch, 64)
         │
Linear: 64 → 24
         │
         ▼
Output: (batch, 24)
```

**Why encoder-only?**
A full encoder-decoder adds a causal decoder with cross-attention over the encoder output. For a fixed-length output horizon (24 steps), this is equivalent to the encoder pooling + linear head — but uses 2× the VRAM. The attention cost `O(seq² × d_model)` scales as `168² × 64 × batch` per layer; adding a decoder means adding another `24² × 64 × batch` cross-attention per layer (marginal) plus the decoder self-attention. Not worth it.

**Why learnable positional encoding?**
Sinusoidal PE was designed for NLP where position=word order with no intrinsic periodicity. Energy time series has *known* periodicities at 24h (diurnal) and 168h (weekly). A learnable PE matrix `(168, 64)` (10.7K parameters) lets the model discover the optimal positional representation from data rather than inheriting NLP priors.

**VRAM Budget (AMP fp16 forward, batch=64):**
| Component | Size |
|---|---|
| Model weights (fp32) | ~0.7 MB |
| Attention maps: batch(64)×heads(4)×seq(168)² per layer (fp16) | ~112 MB × 2 layers |
| Feedforward activations | ~50 MB |
| CUDA allocator overhead | ~150 MB |
| **Total peak** | **~425 MB** |

Both models fit well within the 5,800 MiB effective VRAM of the RTX 4050 Laptop GPU.

## Comparison Summary

| Property | EnergyLSTM | EnergyTransformer |
|---|---|---|
| Parameters | ~1.5M | ~180K |
| Peak VRAM (AMP, batch=64) | ~320 MB | ~425 MB |
| Training time (50 epochs, RTX 4050) | ~20–30 min | ~10–20 min |
| Strengths | Stable on high-variance segments | Better at sudden pattern shifts |
| Weaknesses | Gradient vanishing on very long sequences | Quadratic attention cost limits seq length |
| MLflow name | `EnergyLSTM` | `EnergyTransformer` |

## Training Configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | AdamW | Weight decay regularisation |
| `weight_decay` | 1e-4 | Mild regularisation on large weight matrices |
| `learning_rate` | 1e-3 | Standard for Adam-family optimizers |
| LR schedule | CosineAnnealingLR | Smooth decay without step discontinuities |
| Loss function | HuberLoss (δ=1.0) | Robust to outlier MW spikes |
| `max_epochs` | 50 | Upper bound; early stopping typically triggers around 15–25 |
| `early_stopping_patience` | 7 | Allows brief plateaus without premature stopping |
| `grad_clip_norm` | 1.0 | Prevents gradient explosion in LSTM |
| `grad_accumulation_steps` | 2 | Effective batch = 128 without doubling VRAM |
| Mixed precision | AMP autocast + GradScaler | Halves activation memory |
| `batch_size` | 64 | Safe ceiling for 6GB VRAM with both models |
