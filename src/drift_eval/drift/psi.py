import numpy as np

from drift_eval.config.constants import (
    PSI_LABEL_GREEN,
    PSI_LABEL_RED,
    PSI_LABEL_YELLOW,
    PSI_GREEN,
    PSI_YELLOW,
)


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    buckets: int = 10,
    floor: float = 1e-4,
) -> float:
    """Compute Population Stability Index between two distributions.

    PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct)

    Bins are defined by the quantiles of the expected (training) distribution,
    not equal-width bins. This is correct for right-skewed energy data where
    equal-width bins would have very unequal expected counts.

    Args:
        expected: 1-D array from the training/baseline distribution.
        actual:   1-D array from the current window.
        buckets:  Number of quantile bins (default 10 = deciles).
        floor:    Minimum fraction per bin to avoid log(0). PSI is floored,
                  not clipped, so it remains interpretable.

    Returns:
        PSI value (float). 0 = identical; >0.2 = significant drift.
    """
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)

    # Build quantile breakpoints from the expected distribution
    breakpoints = np.nanquantile(expected, np.linspace(0, 1, buckets + 1))
    # Ensure unique breakpoints (degenerate distributions can have ties)
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = np.maximum(expected_counts / expected_counts.sum(), floor)
    actual_pct = np.maximum(actual_counts / actual_counts.sum(), floor)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def psi_all_features(
    baseline_df,
    current_df,
    feature_cols: list[str],
    buckets: int = 10,
) -> dict[str, float]:
    """Compute PSI for each feature column independently."""
    results: dict[str, float] = {}
    for col in feature_cols:
        if col not in baseline_df.columns or col not in current_df.columns:
            continue
        psi_val = compute_psi(
            baseline_df[col].dropna().to_numpy(),
            current_df[col].dropna().to_numpy(),
            buckets=buckets,
        )
        results[col] = psi_val
    return results


def psi_label(psi_value: float) -> str:
    """Map a PSI value to a severity label."""
    if psi_value < PSI_GREEN:
        return PSI_LABEL_GREEN
    if psi_value < PSI_YELLOW:
        return PSI_LABEL_YELLOW
    return PSI_LABEL_RED
