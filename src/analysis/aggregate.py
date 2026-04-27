"""Aggregation: merge outputs from all models and compute summary tables."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.stats import mean_se, paired_bootstrap_ci, paired_ttest, wilcoxon_test

logger = logging.getLogger(__name__)


def compute_summary_by_group(
    df: pd.DataFrame,
    value_col: str,
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute mean and SE of a metric, grouped by specified columns.

    Default grouping: model_name, model_family, structure_type, condition/control_condition.
    """
    if group_cols is None:
        # Auto-detect
        candidate_cols = [
            "model_name", "model_family", "structure_type",
            "condition", "control_condition",
        ]
        group_cols = [c for c in candidate_cols if c in df.columns]

    results = []
    for name, group in df.groupby(group_cols):
        vals = group[value_col].dropna().values
        if len(vals) == 0:
            continue
        m, se = mean_se(vals)
        row = dict(zip(group_cols, name if isinstance(name, tuple) else [name]))
        row[f"{value_col}_mean"] = m
        row[f"{value_col}_se"] = se
        row["n"] = len(vals)
        results.append(row)

    return pd.DataFrame(results)


def compute_bootstrap_ci_table(
    df: pd.DataFrame,
    metric_col: str,
    group_cols: List[str],
    pair_col: str = "item_id",
    n_iterations: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute paired bootstrap CIs for a metric across ambig-control pairs.

    The DataFrame must contain ambiguous and control values identifiable
    via ``pair_col`` for matching.

    For DataFrames that already have a ``delta`` column, we bootstrap
    that directly.
    """
    if "delta" in df.columns:
        return _bootstrap_delta_col(
            df, metric_col="delta", group_cols=group_cols,
            n_iterations=n_iterations, ci_level=ci_level, seed=seed,
        )

    return pd.DataFrame()


def _bootstrap_delta_col(
    df: pd.DataFrame,
    metric_col: str,
    group_cols: List[str],
    n_iterations: int,
    ci_level: float,
    seed: int,
) -> pd.DataFrame:
    """Bootstrap CI on a column that already represents a paired difference."""
    rows = []
    for name, group in df.groupby(group_cols):
        vals = group[metric_col].dropna().values
        if len(vals) < 2:
            continue
        # Bootstrap the mean of the delta
        rng = np.random.RandomState(seed)
        boot_means = np.array([
            np.mean(rng.choice(vals, size=len(vals), replace=True))
            for _ in range(n_iterations)
        ])
        alpha = 1.0 - ci_level
        ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
        ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

        row = dict(zip(group_cols, name if isinstance(name, tuple) else [name]))
        row[f"{metric_col}_mean"] = float(np.mean(vals))
        row["ci_lower"] = ci_lower
        row["ci_upper"] = ci_upper
        row["n"] = len(vals)

        # Optional significance tests
        if len(vals) >= 3:
            t_stat, p_val = float(np.mean(vals) / (np.std(vals, ddof=1) / np.sqrt(len(vals)))), None
            from scipy.stats import ttest_1samp
            t_stat, p_val = ttest_1samp(vals, 0)
            row["t_statistic"] = float(t_stat)
            row["p_value"] = float(p_val)

        rows.append(row)

    return pd.DataFrame(rows)


def merge_causal_and_masked_summaries(
    causal_df: Optional[pd.DataFrame],
    masked_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Merge summary tables from causal and masked models.

    Standardises column names so both families use ``surprisal_mean``
    (with a note that masked uses pseudo-surprisal).
    """
    dfs = []
    if causal_df is not None and len(causal_df) > 0:
        causal_df = causal_df.copy()
        causal_df["model_family"] = "causal"
        dfs.append(causal_df)
    if masked_df is not None and len(masked_df) > 0:
        masked_df = masked_df.copy()
        masked_df["model_family"] = "masked"
        # Rename pseudo_surprisal columns to surprisal for plotting
        rename_map = {c: c.replace("pseudo_surprisal", "surprisal")
                      for c in masked_df.columns if "pseudo_surprisal" in c}
        masked_df = masked_df.rename(columns=rename_map)
        dfs.append(masked_df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def generate_markdown_report(
    spike_df: Optional[pd.DataFrame] = None,
    recovery_df: Optional[pd.DataFrame] = None,
    bootstrap_df: Optional[pd.DataFrame] = None,
) -> str:
    """Generate a concise markdown summary report."""
    lines = [
        "# Garden Path Recovery — Summary Report",
        "",
        "## Key Findings",
        "",
    ]

    if spike_df is not None and len(spike_df) > 0:
        lines.append("### Disambiguation Spike")
        summary = spike_df.groupby(["model_name", "model_family"]).agg(
            mean_delta=("delta", "mean"),
            n_items=("delta", "count"),
        ).reset_index()
        lines.append("")
        lines.append(summary.to_markdown(index=False))
        lines.append("")

    if recovery_df is not None and len(recovery_df) > 0:
        lines.append("### Recovery Metrics")
        summary = recovery_df.groupby(["model_name", "model_family"]).agg(
            mean_recovery_lag=("recovery_lag", "mean"),
            mean_excess_surprisal=("cumulative_excess_surprisal", "mean"),
            n_items=("recovery_lag", "count"),
        ).reset_index()
        lines.append("")
        lines.append(summary.to_markdown(index=False))
        lines.append("")

    if bootstrap_df is not None and len(bootstrap_df) > 0:
        lines.append("### Bootstrap Confidence Intervals")
        lines.append("")
        lines.append(bootstrap_df.to_markdown(index=False))
        lines.append("")

    return "\n".join(lines)
