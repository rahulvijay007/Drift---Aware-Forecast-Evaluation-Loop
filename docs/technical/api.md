# API Reference

Base URL: `http://localhost:5000`

## POST /predict

Run 24-step energy consumption forecast.

**Request Body:**
```json
{
  "observations": [
    {
      "datetime": "2018-01-01T00:00:00Z",
      "MW": 12345.6,
      "temperature_c": 5.2
    }
  ],
  "model_name": "EnergyLSTM",
  "model_version": null
}
```

- `observations`: Array of at least **168** consecutive hourly records (one week minimum). The last 168 are used as the model input window. Extra rows are accepted and used to compute lag features.
- `model_name`: `"EnergyLSTM"` or `"EnergyTransformer"`. Default: `"EnergyLSTM"`.
- `model_version`: Specific version integer, or `null` to use the Production stage.
- `temperature_c`: Optional. Included in the schema for future use; not yet a model feature.

**Response (200):**
```json
{
  "forecast_mw": [12100.5, 12250.3, ...],
  "horizon_timestamps": ["2018-01-08T00:00:00+00:00", ...],
  "model_name": "EnergyLSTM",
  "model_version": "Production",
  "inference_latency_ms": 4.72,
  "ood_flags": {
    "MW": false,
    "MW_lag_1": false,
    "hour_sin": false
  },
  "drift_status": "GREEN"
}
```

- `forecast_mw`: 24 values in MW (inverse-transformed to original scale).
- `horizon_timestamps`: 24 ISO 8601 UTC timestamps, one per forecast hour.
- `inference_latency_ms`: Wall-clock time from tensor creation to `.numpy()` output.
- `ood_flags`: Per-feature boolean flags. `true` means the feature value was outside the `[q1, q99]` training range. The full set of features is not shown — only those with known bounds from the training split.
- `drift_status`: `"GREEN"` (PSI < 0.1), `"YELLOW"` (0.1–0.2), or `"RED"` (≥ 0.2) from the most recent daily drift report on disk.

**Errors:**
- `422`: Fewer than 168 observations, or malformed payload.
- `503`: Model not yet loaded (startup race condition).

---

## GET /health

```json
{
  "status": "ok",
  "model_loaded": true,
  "gpu_available": true,
  "model_name": "EnergyLSTM",
  "model_version": "Production"
}
```

---

## GET /drift-status

Returns the most recent daily drift report from `data/baselines/drift_reports/`.

```json
{
  "date": "2018-01-15",
  "psi_scores": {
    "MW": 0.04,
    "MW_lag_1": 0.03,
    "hour_sin": 0.01
  },
  "flagged_features": [],
  "overall_status": "GREEN",
  "timestamp": "2018-01-15T08:00:00.123456"
}
```

---

## GET /metrics

Returns the most recent weekly evaluation run from MLflow.

```json
{
  "run_id": "abc123def456",
  "week": "2018-W03",
  "metrics": {
    "eval_rmse": 342.5,
    "eval_mae": 251.3,
    "eval_mape": 2.87
  }
}
```

---

## Example: PowerShell

```powershell
# Build observation list (replace with real data)
$obs = 1..170 | ForEach-Object {
    @{
        datetime = "2018-01-0${([math]::Floor(($_ - 1) / 24) + 1)}T$("{0:D2}" -f (($_ - 1) % 24)):00:00Z"
        MW = 12000.0 + $_ * 10
    }
}

$body = @{ observations = $obs; model_name = "EnergyLSTM" } | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post `
    -Uri "http://localhost:5000/predict" `
    -ContentType "application/json" `
    -Body $body
```

## Example: curl (Bash)

```bash
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"observations": [...], "model_name": "EnergyLSTM"}' | python -m json.tool
```
