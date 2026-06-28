import numpy as np
import pytest

from drift_eval.evaluation.metrics import mae, mape, rmse, smape, all_metrics


def test_perfect_forecast_rmse_zero():
    y = np.array([100.0, 200.0, 300.0])
    assert rmse(y, y) == 0.0


def test_perfect_forecast_mae_zero():
    y = np.array([100.0, 200.0])
    assert mae(y, y) == 0.0


def test_mape_epsilon_guards_division_by_zero():
    y_true = np.array([0.0, 100.0])
    y_pred = np.array([10.0, 110.0])
    result = mape(y_true, y_pred, epsilon=1.0)
    assert np.isfinite(result)


def test_mape_known_value():
    y_true = np.array([100.0])
    y_pred = np.array([110.0])
    result = mape(y_true, y_pred)
    assert abs(result - 10.0) < 1e-6  # 10% error


def test_smape_symmetric():
    y_true = np.array([100.0])
    y_pred = np.array([110.0])
    assert smape(y_true, y_pred) == smape(y_pred, y_true)


def test_all_metrics_returns_all_keys():
    y = np.random.randn(100) + 100
    m = all_metrics(y, y + 1)
    assert set(m.keys()) == {"rmse", "mae", "mape", "smape"}
