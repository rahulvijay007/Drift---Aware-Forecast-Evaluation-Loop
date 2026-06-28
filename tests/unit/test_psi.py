import numpy as np
import pytest

from drift_eval.drift.psi import compute_psi, psi_label


def test_identical_distributions_psi_near_zero():
    arr = np.random.default_rng(42).normal(0, 1, 1000)
    psi = compute_psi(arr, arr.copy())
    assert psi < 0.05


def test_shifted_distribution_psi_above_threshold():
    rng = np.random.default_rng(42)
    expected = rng.normal(0, 1, 1000)
    actual = rng.normal(3, 1, 1000)  # shifted by 3 std devs
    psi = compute_psi(expected, actual)
    assert psi > 0.2


def test_psi_is_non_negative():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 10, 500)
    b = rng.uniform(5, 15, 500)
    assert compute_psi(a, b) >= 0.0


def test_empty_bins_handled_gracefully():
    # Highly concentrated distribution with many empty bins
    expected = np.ones(100) * 5.0
    actual = np.ones(100) * 5.0 + np.random.randn(100) * 0.01
    # Should not raise ZeroDivisionError or log(0) error
    psi = compute_psi(expected, actual)
    assert np.isfinite(psi)


def test_psi_label_green():
    assert psi_label(0.05) == "GREEN"


def test_psi_label_yellow():
    assert psi_label(0.15) == "YELLOW"


def test_psi_label_red():
    assert psi_label(0.25) == "RED"
