"""Aggregate results from all model families and compute summary tables.

Usage:
    python -m src.scripts.aggregate_results --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.analysis.aggregate import (
    compute_bootstrap_ci_table,
    compute_summary_by_group,
    generate_markdown_report,
    merge_causal_and_masked_summaries,
)
from src.analysis.recovery import compute_recovery_curves, compute_recovery_metrics
from src.analysis.surprisal import compute_disambiguation_spike
from src.utils.io import ensure_dir, load_config, load_csv, save_csv
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Aggregate outputs and produce summary tables."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Aggregate results.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    from src.utils.io import resolve_path
    tables_dir = Path(resolve_path(cfg, "tables_dir"))
    ensure_dir(tables_dir)

    recovery_cfg = cfg.get("recovery", {})
    bootstrap_cfg = cfg.get("bootstrap", {})

    # ── Load available data ────────────────────────────────────────
    causal_path = tables_dir / "causal_surprisal.csv"
    masked_path = tables_dir / "masked_pseudo_surprisal.csv"

    causal_df = load_csv(causal_path) if causal_path.exists() else None
    masked_df = load_csv(masked_path) if masked_path.exists() else None

    if causal_df is None and masked_df is None:
        logger.error("No model output files found. Run scoring scripts first.")
        return

    spike_dfs = []
    recovery_dfs = []

    # ── Causal analysis ────────────────────────────────────────────
    if causal_df is not None:
        logger.info("Processing causal surprisal data (%d rows)", len(causal_df))

        # Disambiguation spike
        spike = compute_disambiguation_spike(causal_df, metric_col="surprisal")
        if len(spike) > 0:
            save_csv(spike, tables_dir / "causal_disambiguation_spike.csv")
            spike_dfs.append(spike)

        # Recovery metrics
        recovery = compute_recovery_metrics(
            causal_df,
            epsilon=recovery_cfg.get("epsilon", 0.5),
            k=recovery_cfg.get("k", 2),
            window_W=recovery_cfg.get("window_W", 5),
            metric_col="surprisal",
        )
        if len(recovery) > 0:
            save_csv(recovery, tables_dir / "causal_recovery_metrics.csv")
            recovery_dfs.append(recovery)

        # Recovery curves
        curves = compute_recovery_curves(causal_df, metric_col="surprisal")
        if len(curves) > 0:
            save_csv(curves, tables_dir / "causal_recovery_curves.csv")

        # Summary by group
        summary = compute_summary_by_group(
            causal_df, value_col="surprisal",
            group_cols=["model_name", "model_family", "structure_type", "condition"],
        )
        if len(summary) > 0:
            save_csv(summary, tables_dir / "causal_summary.csv")

    # ── Masked analysis ────────────────────────────────────────────
    if masked_df is not None:
        logger.info("Processing masked pseudo-surprisal data (%d rows)", len(masked_df))

        spike = compute_disambiguation_spike(masked_df, metric_col="pseudo_surprisal")
        if len(spike) > 0:
            save_csv(spike, tables_dir / "masked_disambiguation_spike.csv")
            spike_dfs.append(spike)

        recovery = compute_recovery_metrics(
            masked_df,
            epsilon=recovery_cfg.get("epsilon", 0.5),
            k=recovery_cfg.get("k", 2),
            window_W=recovery_cfg.get("window_W", 5),
            metric_col="pseudo_surprisal",
        )
        if len(recovery) > 0:
            save_csv(recovery, tables_dir / "masked_recovery_metrics.csv")
            recovery_dfs.append(recovery)

        curves = compute_recovery_curves(masked_df, metric_col="pseudo_surprisal")
        if len(curves) > 0:
            save_csv(curves, tables_dir / "masked_recovery_curves.csv")

        summary = compute_summary_by_group(
            masked_df, value_col="pseudo_surprisal",
            group_cols=["model_name", "model_family", "structure_type", "condition"],
        )
        if len(summary) > 0:
            save_csv(summary, tables_dir / "masked_summary.csv")

    # ── Combined analysis ──────────────────────────────────────────
    all_spikes = pd.concat(spike_dfs, ignore_index=True) if spike_dfs else None
    all_recovery = pd.concat(recovery_dfs, ignore_index=True) if recovery_dfs else None

    # Bootstrap CIs
    bootstrap_ci = None
    if all_spikes is not None and len(all_spikes) > 0:
        bootstrap_ci = compute_bootstrap_ci_table(
            all_spikes,
            metric_col="delta",
            group_cols=["model_name", "model_family", "structure_type"],
            n_iterations=bootstrap_cfg.get("n_iterations", 10000),
            ci_level=bootstrap_cfg.get("ci_level", 0.95),
            seed=cfg.get("seed", 42),
        )
        if len(bootstrap_ci) > 0:
            save_csv(bootstrap_ci, tables_dir / "bootstrap_ci.csv")

    # Summary report
    report = generate_markdown_report(
        spike_df=all_spikes,
        recovery_df=all_recovery,
        bootstrap_df=bootstrap_ci,
    )
    report_path = tables_dir / "summary_report.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Summary report saved to %s", report_path)

    logger.info("Aggregation complete.")


if __name__ == "__main__":
    main()
