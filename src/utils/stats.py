"""Statistical utilities: bootstrap CIs, paired tests."""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


def paired_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_iterations: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 42,
    statistic: str = "mean_diff",
) -> Tuple[float, float, float]:
    """Paired bootstrap confidence interval for the difference x - y.

    Args:
        x: Observations from condition A (length N).
        y: Observations from condition B (length N).
        n_iterations: Number of bootstrap resamples.
        ci_level: Confidence level (e.g. 0.95).
        seed: Random seed.
        statistic: ``mean_diff`` (default).

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    assert len(x) == len(y), "Arrays must have equal length for paired bootstrap."
    rng = np.random.RandomState(seed)
    diffs = x - y
    point = float(np.mean(diffs))

    boot_means = np.empty(n_iterations)
    n = len(diffs)
    for i in range(n_iterations):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = np.mean(diffs[idx])

    alpha = 1.0 - ci_level
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return point, ci_lower, ci_upper


def paired_ttest(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-sided paired t-test.  Returns (t_statistic, p_value)."""
    t, p = sp_stats.ttest_rel(x, y)
    return float(t), float(p)


def wilcoxon_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Wilcoxon signed-rank test.  Returns (statistic, p_value)."""
    stat, p = sp_stats.wilcoxon(x, y)
    return float(stat), float(p)


def mean_se(arr: np.ndarray) -> Tuple[float, float]:
    """Return (mean, standard_error)."""
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return m, se
