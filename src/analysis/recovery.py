"""Post-disambiguation recovery metrics.

Implements:
- Disambiguation delta
- Rolling-window post-disambiguation difference
- Recovery lag (first recovery point)
- Cumulative excess surprisal
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_recovery_metrics(
    surprisal_df: pd.DataFrame,
    epsilon: float = 0.5,
    k: int = 2,
    window_W: int = 5,
    metric_col: str = "surprisal",
) -> pd.DataFrame:
    """Compute post-disambiguation recovery metrics for ambig-control pairs.

    For each (item_id, model_name):
      1. Find the disambiguation word position.
      2. Compute word-by-word surprisal difference (ambig − control).
      3. Compute recovery lag: first position after disambiguation where
         the difference stays below epsilon for k consecutive words.
      4. Compute cumulative excess surprisal over a window of size W.

    Args:
        surprisal_df: DataFrame with columns item_id, model_name, condition,
            word_index, <metric_col>, is_disambiguator.
        epsilon: Recovery threshold.
        k: Number of consecutive words below epsilon.
        window_W: Post-disambiguation window size.
        metric_col: Column name for the surprisal metric.

    Returns:
        DataFrame with recovery metrics per item × model.
    """
    # Get disambiguation positions
    disambig_positions = (
        surprisal_df[surprisal_df["is_disambiguator"]]
        .groupby(["item_id", "model_name", "condition"])["word_index"]
        .first()
        .to_dict()
    )

    # Group by (item_id, model_name)
    ambig_data = surprisal_df[surprisal_df["condition"] == "ambiguous"]
    control_data = surprisal_df[surprisal_df["condition"] != "ambiguous"]

    rows = []
    for (item_id, model_name), a_group in ambig_data.groupby(
        ["item_id", "model_name"]
    ):
        disambig_idx = disambig_positions.get(
            (item_id, model_name, "ambiguous")
        )
        if disambig_idx is None:
            continue

        a_surp = (
            a_group.set_index("word_index")[metric_col]
            .sort_index()
        )

        # Find matching controls
        matching = control_data[
            (control_data["item_id"] == item_id)
            & (control_data["model_name"] == model_name)
        ]

        for ctrl_cond, c_group in matching.groupby("condition"):
            c_surp = (
                c_group.set_index("word_index")[metric_col]
                .sort_index()
            )

            # Compute difference at and after disambiguation
            common_positions = sorted(
                set(a_surp.index) & set(c_surp.index)
            )
            post_positions = [
                p for p in common_positions if p >= disambig_idx
            ]

            if not post_positions:
                continue

            # Disambiguation spike
            disambig_delta = float(
                a_surp.get(disambig_idx, 0) - c_surp.get(disambig_idx, 0)
            )

            # Post-disambiguation differences
            diffs = []
            for p in post_positions:
                diffs.append((p, float(a_surp[p] - c_surp[p])))

            # Recovery lag
            recovery_point = _find_recovery_point(
                diffs, epsilon=epsilon, k=k
            )

            recovery_lag = (
                recovery_point - disambig_idx
                if recovery_point is not None
                else None
            )

            # Cumulative excess surprisal
            window_end = disambig_idx + window_W
            window_diffs = [d for p, d in diffs if p <= window_end]
            cumulative_excess = sum(max(0, d) for d in window_diffs)

            rows.append(
                {
                    "item_id": item_id,
                    "model_name": a_group["model_name"].iloc[0],
                    "model_family": a_group["model_family"].iloc[0],
                    "structure_type": a_group["structure_type"].iloc[0],
                    "control_condition": ctrl_cond,
                    "disambiguation_idx": disambig_idx,
                    "disambiguation_delta": disambig_delta,
                    "recovery_lag": recovery_lag,
                    "recovery_point": recovery_point,
                    "cumulative_excess_surprisal": cumulative_excess,
                    "window_W": window_W,
                    "epsilon": epsilon,
                    "k": k,
                }
            )

    result = pd.DataFrame(rows)
    logger.info("Recovery metrics: %d rows", len(result))
    return result


def _find_recovery_point(
    diffs: List[Tuple[int, float]],
    epsilon: float,
    k: int,
) -> Optional[int]:
    """Find the first position where the difference stays below epsilon
    for k consecutive words.

    Args:
        diffs: List of (word_position, difference) tuples, sorted by position.
        epsilon: Threshold.
        k: Required consecutive count.

    Returns:
        Word position of recovery, or None if not recovered.
    """
    if len(diffs) < k:
        return None

    # Skip the disambiguation word itself (first position)
    post_diffs = diffs[1:] if diffs else []

    consecutive = 0
    for pos, diff in post_diffs:
        if abs(diff) < epsilon:
            consecutive += 1
            if consecutive >= k:
                # Return the position where the streak started
                return pos - k + 1
        else:
            consecutive = 0

    return None


def compute_recovery_curves(
    surprisal_df: pd.DataFrame,
    metric_col: str = "surprisal",
) -> pd.DataFrame:
    """Build per-position surprisal difference curves for plotting.

    Returns a DataFrame with columns: item_id, model_name, model_family,
    structure_type, control_condition, relative_position, surprisal_diff.
    """
    disambig_positions = (
        surprisal_df[surprisal_df["is_disambiguator"]]
        .groupby(["item_id", "model_name", "condition"])["word_index"]
        .first()
        .to_dict()
    )

    ambig_data = surprisal_df[surprisal_df["condition"] == "ambiguous"]
    control_data = surprisal_df[surprisal_df["condition"] != "ambiguous"]

    rows = []
    for (item_id, model_name), a_group in ambig_data.groupby(
        ["item_id", "model_name"]
    ):
        disambig_idx = disambig_positions.get(
            (item_id, model_name, "ambiguous")
        )
        if disambig_idx is None:
            continue

        a_surp = a_group.set_index("word_index")[metric_col].sort_index()

        matching = control_data[
            (control_data["item_id"] == item_id)
            & (control_data["model_name"] == model_name)
        ]

        for ctrl_cond, c_group in matching.groupby("condition"):
            c_surp = c_group.set_index("word_index")[metric_col].sort_index()

            common = sorted(set(a_surp.index) & set(c_surp.index))
            for pos in common:
                rows.append(
                    {
                        "item_id": item_id,
                        "model_name": model_name,
                        "model_family": a_group["model_family"].iloc[0],
                        "structure_type": a_group["structure_type"].iloc[0],
                        "control_condition": ctrl_cond,
                        "word_index": pos,
                        "relative_position": pos - disambig_idx,
                        "surprisal_diff": float(a_surp[pos] - c_surp[pos]),
                    }
                )

    return pd.DataFrame(rows)
