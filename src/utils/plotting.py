"""Publication-ready plotting helpers (matplotlib only)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Default style ──────────────────────────────────────────────
DEFAULT_STYLE: Dict[str, Any] = {
    "font_size": 10,
    "line_width": 1.5,
    "dpi": 300,
    "format": ["png", "pdf"],
}

# A small colour palette for consistency
PALETTE = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # grey
]


def apply_style(style: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Apply matplotlib rc-params from a style dict."""
    s = {**DEFAULT_STYLE, **(style or {})}
    plt.rcParams.update({
        "font.size": s["font_size"],
        "lines.linewidth": s["line_width"],
        "figure.dpi": s["dpi"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })
    return s


def save_figure(
    fig: plt.Figure,
    path: str | Path,
    formats: Optional[List[str]] = None,
    dpi: int = 300,
) -> None:
    """Save a figure in one or more formats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    formats = formats or DEFAULT_STYLE["format"]
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=dpi, format=fmt)
        logger.info("Saved figure -> %s", out)
    plt.close(fig)


def plot_surprisal_curves(
    df: pd.DataFrame,
    title: str = "Word Surprisal",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
) -> plt.Figure:
    """Plot word surprisal curves for multiple conditions.

    Expects columns: word_index, word, surprisal, condition.
    """
    s = apply_style(style)
    fig, ax = plt.subplots(figsize=(8, 3.5))

    conditions = df["condition"].unique()
    for i, cond in enumerate(conditions):
        sub = df[df["condition"] == cond].sort_values("word_index")
        ax.plot(
            sub["word_index"], sub["surprisal"],
            marker="o", markersize=3, color=PALETTE[i % len(PALETTE)],
            label=cond,
        )

    ax.set_xlabel("Word position")
    ax.set_ylabel("Surprisal (bits)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=s["font_size"] - 1)

    # Add word labels if few enough positions
    words_row = df.drop_duplicates("word_index").sort_values("word_index")
    if len(words_row) <= 20:
        ax.set_xticks(words_row["word_index"])
        ax.set_xticklabels(words_row["word"], rotation=45, ha="right", fontsize=7)

    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig


def plot_disambiguation_spike(
    df: pd.DataFrame,
    title: str = "Disambiguation Spike",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
) -> plt.Figure:
    """Bar chart of surprisal at disambiguation word: ambiguous vs. control.

    Expects columns: model_name, condition, surprisal (one row per model × condition).
    """
    s = apply_style(style)
    models = df["model_name"].unique()
    conditions = df["condition"].unique()
    n_models = len(models)
    n_cond = len(conditions)

    fig, ax = plt.subplots(figsize=(max(4, n_models * 1.2), 4))
    x = np.arange(n_models)
    width = 0.8 / n_cond

    for j, cond in enumerate(conditions):
        sub = df[df["condition"] == cond]
        vals = [float(sub[sub["model_name"] == m]["surprisal"].values[0])
                if m in sub["model_name"].values else 0 for m in models]
        ax.bar(x + j * width, vals, width,
               label=cond, color=PALETTE[j % len(PALETTE)])

    ax.set_xticks(x + width * (n_cond - 1) / 2)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Surprisal (bits)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=s["font_size"] - 1)
    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig


def plot_recovery_curve(
    df: pd.DataFrame,
    title: str = "Post-Disambiguation Recovery",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
) -> plt.Figure:
    """Line plot of surprisal difference (ambig − control) after disambiguation.

    Expects columns: relative_position, surprisal_diff, model_name.
    """
    s = apply_style(style)
    fig, ax = plt.subplots(figsize=(6, 3.5))

    models = df["model_name"].unique()
    for i, m in enumerate(models):
        sub = df[df["model_name"] == m].sort_values("relative_position")
        ax.plot(sub["relative_position"], sub["surprisal_diff"],
                marker="o", markersize=3, color=PALETTE[i % len(PALETTE)], label=m)

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Words after disambiguation")
    ax.set_ylabel("Surprisal diff (ambig − control)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=s["font_size"] - 1)
    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig


def plot_hidden_state_heatmap(
    matrix: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str = "Hidden-State Distance",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
    cmap: str = "viridis",
) -> plt.Figure:
    """Heatmap with rows = layers, cols = word positions."""
    s = apply_style(style)
    fig, ax = plt.subplots(figsize=(max(6, len(col_labels) * 0.5), max(3, len(row_labels) * 0.3)))

    im = ax.imshow(matrix, aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig


def plot_attention_heatmap(
    matrix: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str = "Attention Distribution",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
    cmap: str = "Blues",
) -> plt.Figure:
    """Attention heatmap from source tokens (rows) to target tokens (cols)."""
    s = apply_style(style)
    fig, ax = plt.subplots(figsize=(max(6, len(col_labels) * 0.4), max(3, len(row_labels) * 0.4)))

    im = ax.imshow(matrix, aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig


def plot_model_comparison_bar(
    df: pd.DataFrame,
    metric_col: str,
    title: str = "Model Comparison",
    ylabel: str = "",
    output_path: Optional[str | Path] = None,
    style: Optional[Dict[str, Any]] = None,
) -> plt.Figure:
    """Grouped bar chart comparing models on a single metric.

    Expects columns: model_name, model_family, <metric_col>.
    Optionally: ci_lower, ci_upper for error bars.
    """
    s = apply_style(style)
    fig, ax = plt.subplots(figsize=(6, 4))

    families = df["model_family"].unique()
    models = df["model_name"].unique()
    x = np.arange(len(models))

    bars = ax.bar(x, df.set_index("model_name").loc[models, metric_col].values,
                  color=[PALETTE[0] if df[df["model_name"] == m]["model_family"].iloc[0] == families[0]
                         else PALETTE[1] for m in models])

    if "ci_lower" in df.columns and "ci_upper" in df.columns:
        vals = df.set_index("model_name").loc[models]
        yerr_low = vals[metric_col] - vals["ci_lower"]
        yerr_high = vals["ci_upper"] - vals[metric_col]
        ax.errorbar(x, vals[metric_col], yerr=[yerr_low, yerr_high],
                     fmt="none", color="black", capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel(ylabel or metric_col)
    ax.set_title(title)
    fig.tight_layout()
    if output_path:
        save_figure(fig, output_path, formats=s.get("format"), dpi=s["dpi"])
    return fig
