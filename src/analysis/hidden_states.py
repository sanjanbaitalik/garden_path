"""Hidden-state geometry analysis.

Computes distance metrics between ambiguous and control sentence
representations at aligned word positions, per layer.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.base import SentenceResult

logger = logging.getLogger(__name__)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance = 1 - cosine_similarity."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - dot / (norm_a * norm_b)


def l1_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Manhattan (L1) distance."""
    return float(np.sum(np.abs(a - b)))


def compute_hidden_state_distances(
    ambig_result: SentenceResult,
    control_result: SentenceResult,
) -> pd.DataFrame:
    """Compare hidden states between an ambiguous and control sentence pair.

    For each shared word position and each layer, computes cosine distance
    and L1 distance between the word-level hidden states.

    Returns:
        Long-format DataFrame with columns: item_id, model_name,
        model_family, structure_type, control_condition, layer,
        word_index, word_ambig, word_control, cosine_dist, l1_dist.
    """
    if ambig_result.word_hidden_states is None or control_result.word_hidden_states is None:
        logger.warning("No hidden states for item %s", ambig_result.item_id)
        return pd.DataFrame()

    n_words = min(len(ambig_result.words), len(control_result.words))
    layers = sorted(
        set(ambig_result.word_hidden_states.keys())
        & set(control_result.word_hidden_states.keys())
    )

    rows = []
    for layer in layers:
        hs_a = ambig_result.word_hidden_states[layer]
        hs_c = control_result.word_hidden_states[layer]
        for w_idx in range(n_words):
            rows.append(
                {
                    "item_id": ambig_result.item_id,
                    "model_name": ambig_result.model_name,
                    "model_family": ambig_result.model_family,
                    "structure_type": ambig_result.structure_type,
                    "control_condition": control_result.condition,
                    "layer": layer,
                    "word_index": w_idx,
                    "word_ambig": ambig_result.words[w_idx] if w_idx < len(ambig_result.words) else "",
                    "word_control": control_result.words[w_idx] if w_idx < len(control_result.words) else "",
                    "cosine_dist": cosine_distance(hs_a[w_idx], hs_c[w_idx]),
                    "l1_dist": l1_distance(hs_a[w_idx], hs_c[w_idx]),
                }
            )

    df = pd.DataFrame(rows)
    logger.info(
        "Hidden-state distances: %d rows (%d layers × %d words)",
        len(df), len(layers), n_words,
    )
    return df


def batch_compute_hidden_state_distances(
    results: List[SentenceResult],
) -> pd.DataFrame:
    """Compute hidden-state distances for all ambiguous-control pairs.

    Pairs are matched by (item_id, model_name).
    """
    # Group by (item_id, model_name)
    groups: Dict[Tuple[str, str], Dict[str, SentenceResult]] = {}
    for r in results:
        key = (r.item_id, r.model_name)
        groups.setdefault(key, {})[r.condition] = r

    all_dfs = []
    for (item_id, model_name), cond_map in groups.items():
        ambig = cond_map.get("ambiguous")
        if ambig is None:
            continue
        for cond_name, ctrl in cond_map.items():
            if cond_name == "ambiguous":
                continue
            df = compute_hidden_state_distances(ambig, ctrl)
            if len(df) > 0:
                all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


def build_distance_matrix(
    df: pd.DataFrame,
    metric: str = "cosine_dist",
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Pivot hidden-state distances into a matrix (layers × word positions).

    Returns:
        (matrix, row_labels, col_labels) where rows = layers and cols = words.
    """
    if df.empty:
        return np.array([[]]), [], []

    pivot = df.pivot_table(
        index="layer", columns="word_index", values=metric, aggfunc="mean"
    )
    matrix = pivot.values
    row_labels = [f"Layer {l}" for l in pivot.index]

    # Try to get word labels
    word_lookup = {}
    for _, row in df.iterrows():
        word_lookup[row["word_index"]] = row["word_ambig"]
    col_labels = [word_lookup.get(c, str(c)) for c in pivot.columns]

    return matrix, row_labels, col_labels
