"""Generate publication-ready figures from aggregated results.

Usage:
    python -m src.scripts.make_figures --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.hidden_states import build_distance_matrix
from src.utils.io import ensure_dir, load_config, load_csv
from src.utils.logging_utils import setup_logging
from src.utils.plotting import (
    apply_style,
    plot_attention_heatmap,
    plot_disambiguation_spike,
    plot_hidden_state_heatmap,
    plot_model_comparison_bar,
    plot_recovery_curve,
    plot_surprisal_curves,
    save_figure,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Generate all publication-ready figures."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Generate figures.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fig_cfg = cfg.get("figure", {})
    style = {
        "font_size": fig_cfg.get("font_size", 10),
        "line_width": fig_cfg.get("line_width", 1.5),
        "dpi": fig_cfg.get("dpi", 300),
        "format": fig_cfg.get("format", ["png", "pdf"]),
    }
    apply_style(style)

    from src.utils.io import resolve_path
    tables_dir = Path(resolve_path(cfg, "tables_dir"))
    figures_dir = Path(resolve_path(cfg, "figures_dir"))
    ensure_dir(figures_dir)

    # ── 1. Surprisal curves ────────────────────────────────────────
    _plot_surprisal(tables_dir, figures_dir, style, family="causal",
                    metric_col="surprisal")
    _plot_surprisal(tables_dir, figures_dir, style, family="masked",
                    metric_col="pseudo_surprisal")

    # ── 2. Disambiguation spike ────────────────────────────────────
    for family in ["causal", "masked"]:
        spike_path = tables_dir / f"{family}_disambiguation_spike.csv"
        if spike_path.exists():
            spike_df = load_csv(spike_path)
            # Make bar chart data
            bar_data = []
            for _, row in spike_df.iterrows():
                bar_data.append({
                    "model_name": row["model_name"],
                    "condition": "ambiguous",
                    "surprisal": row["ambig_surprisal"],
                })
                bar_data.append({
                    "model_name": row["model_name"],
                    "condition": row["control_condition"],
                    "surprisal": row["control_surprisal"],
                })
            bar_df = pd.DataFrame(bar_data)
            # Average across items
            bar_avg = bar_df.groupby(["model_name", "condition"]).agg(
                surprisal=("surprisal", "mean")
            ).reset_index()
            plot_disambiguation_spike(
                bar_avg,
                title=f"Disambiguation Spike ({family.title()})",
                output_path=figures_dir / f"{family}_disambiguation_spike",
                style=style,
            )

    # ── 3. Recovery curves ─────────────────────────────────────────
    for family in ["causal", "masked"]:
        curves_path = tables_dir / f"{family}_recovery_curves.csv"
        if curves_path.exists():
            curves_df = load_csv(curves_path)
            # Average across items
            avg_curves = curves_df.groupby(
                ["model_name", "relative_position"]
            ).agg(surprisal_diff=("surprisal_diff", "mean")).reset_index()
            plot_recovery_curve(
                avg_curves,
                title=f"Post-Disambiguation Recovery ({family.title()})",
                output_path=figures_dir / f"{family}_recovery_curve",
                style=style,
            )

    # ── 4. Hidden-state heatmaps ───────────────────────────────────
    hs_path = tables_dir / "hidden_state_distances.csv"
    if hs_path.exists():
        hs_df = load_csv(hs_path)
        for model_name in hs_df["model_name"].unique():
            sub = hs_df[hs_df["model_name"] == model_name]
            matrix, row_labels, col_labels = build_distance_matrix(
                sub, metric="cosine_dist"
            )
            if matrix.size > 0:
                plot_hidden_state_heatmap(
                    matrix, row_labels, col_labels,
                    title=f"Hidden-State Cosine Distance — {model_name}",
                    output_path=figures_dir / f"hidden_state_{model_name}",
                    style=style,
                )

    # ── 5. Attention heatmaps ──────────────────────────────────────
    attn_path = tables_dir / "attention_summary.csv"
    if attn_path.exists():
        attn_df = load_csv(attn_path)
        # Summarize: average per model × layer
        if len(attn_df) > 0:
            avg_attn = attn_df.groupby(["model_name", "layer"]).agg(
                mean_entropy=("disambig_entropy", "mean"),
                mean_mass=("mass_to_ambig_region", "mean"),
            ).reset_index()
            for model_name in avg_attn["model_name"].unique():
                sub = avg_attn[avg_attn["model_name"] == model_name]
                layers = sub["layer"].values
                vals = sub[["mean_entropy", "mean_mass"]].values
                plot_attention_heatmap(
                    vals.T,
                    row_labels=["Entropy", "Mass to Region"],
                    col_labels=[f"L{l}" for l in layers],
                    title=f"Attention Summary — {model_name}",
                    output_path=figures_dir / f"attention_{model_name}",
                    style=style,
                )

    # ── 6. Model comparison bars ───────────────────────────────────
    for family in ["causal", "masked"]:
        recovery_path = tables_dir / f"{family}_recovery_metrics.csv"
        if recovery_path.exists():
            rec_df = load_csv(recovery_path)
            summary = rec_df.groupby(["model_name", "model_family"]).agg(
                recovery_lag=("recovery_lag", "mean"),
                cumulative_excess_surprisal=("cumulative_excess_surprisal", "mean"),
            ).reset_index()
            if len(summary) > 0:
                plot_model_comparison_bar(
                    summary,
                    metric_col="cumulative_excess_surprisal",
                    title=f"Cumulative Excess Surprisal ({family.title()})",
                    ylabel="Excess Surprisal (bits)",
                    output_path=figures_dir / f"{family}_model_comparison",
                    style=style,
                )

    logger.info("All figures saved to %s", figures_dir)


def _plot_surprisal(
    tables_dir: Path,
    figures_dir: Path,
    style: dict,
    family: str,
    metric_col: str,
) -> None:
    """Plot per-model surprisal curves."""
    if family == "causal":
        path = tables_dir / "causal_surprisal.csv"
    else:
        path = tables_dir / "masked_pseudo_surprisal.csv"

    if not path.exists():
        return

    df = load_csv(path)

    for model_name in df["model_name"].unique():
        for stype in df["structure_type"].unique():
            sub = df[
                (df["model_name"] == model_name)
                & (df["structure_type"] == stype)
            ]
            if len(sub) == 0:
                continue
            # Average across items
            avg = sub.groupby(["word_index", "condition"]).agg(
                surprisal=(metric_col, "mean"),
                word=("word", "first"),
            ).reset_index()
            plot_surprisal_curves(
                avg,
                title=f"{metric_col.replace('_', ' ').title()} — {model_name} / {stype}",
                output_path=figures_dir / f"{family}_{model_name}_{stype}_surprisal",
                style=style,
            )


if __name__ == "__main__":
    main()
