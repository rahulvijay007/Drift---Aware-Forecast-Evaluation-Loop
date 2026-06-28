# Project Overview

## The Problem

Electricity grids must balance supply and demand in real time — every megawatt of unexpected demand must be met by generation capacity standing by. Accurate short-term forecasts (24 hours ahead) help grid operators plan which power plants to dispatch, when to buy from neighbouring regions, and how to manage reserves.

The straightforward approach — train a model on historical data, deploy it, use its predictions — works fine initially. The problem is that electricity consumption patterns are not static:

- **Seasonal shifts**: A model trained on winter data underestimates air conditioning load in summer
- **Industrial changes**: Factory openings, closures, or shift changes alter load profiles permanently
- **Weather extremes**: Polar vortex events or heatwaves push demand far outside the training distribution
- **Long-term trends**: Electrification of transport and heating gradually increases baseline demand

Without any monitoring, a deployed model silently degrades as the real world drifts away from what it was trained on. Errors grow, but nobody knows until they become consequential.

## What This Project Does

This project makes the **full forecasting lifecycle explicit and observable**:

1. **Data ingestion**: Raw grid data is loaded, UTC-normalised, and validated for physical plausibility before any modelling begins. Garbage in should be caught at the gate, not discovered after training.

2. **Feature engineering**: The raw MW timeseries is transformed into learnable features — lag values, rolling statistics, and cyclical time encodings — that capture the patterns a model can learn from.

3. **Model training**: Two architectures (LSTM and Transformer) are trained, with all parameters and metrics logged to MLflow for reproducibility and comparison.

4. **Serving**: A REST API wraps the trained model, loading it once at startup and serving predictions with sub-10ms inference latency. Every prediction response includes metadata: which model version was used, how long inference took, and whether any input values fell outside the training range.

5. **Drift detection**: A daily check computes how much the current week's feature distributions differ from the training data (using PSI, Population Stability Index). Features showing significant drift are flagged before they cause prediction errors.

6. **Continuous evaluation**: A weekly evaluation computes prediction accuracy on recent actuals. A rising MAPE trend over three consecutive weeks automatically signals that the model should be retrained.

## Why This Matters

The value is not just in making forecasts — it is in knowing *when the forecasts can no longer be trusted* and having a clear mechanism to act on that signal. This project demonstrates that machine learning in production is not a one-time deployment but a continuous loop of evaluation and adaptation.

## Key Technologies

| Technology | Role |
|---|---|
| PyTorch | Neural network training (LSTM, Transformer) |
| MLflow | Experiment tracking, model registry |
| Flask | REST API serving |
| Pydantic | Request/response validation |
| pandas / numpy | Data manipulation |
| scikit-learn | Preprocessing (MinMaxScaler) |
| holidays | US Federal holiday calendar |
