"""Attention diagnostics.

Extracts attention summaries around the disambiguation region.
These are secondary diagnostics — the primary claims should rely on
probability-based and hidden-state metrics.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.base import SentenceResult

logger = logging.getLogger(__name__)


def compute_attention_entropy(attn_row: np.ndarray) -> float:
    """Compute Shannon entropy of an attention distribution.

    Args:
        attn_row: 1-D array (attention weights from one source token).

    Returns:
        Entropy in nats.
    """
    # Filter near-zero to avoid log(0)
    p = attn_row[attn_row > 1e-12]
    return float(-np.sum(p * np.log(p)))


def compute_attention_to_region(
    attn_matrix: np.ndarray,
    source_idx: int,
    target_indices: List[int],
) -> float:
    """Sum of attention from source_idx to all target_indices.

    Args:
        attn_matrix: (n_words, n_words) attention for one head.
        source_idx: Source word index.
        target_indices: Target word indices.

    Returns:
        Total attention mass from source to targets.
    """
    return float(np.sum(attn_matrix[source_idx, target_indices]))


def extract_attention_summary(
    result: SentenceResult,
    disambiguation_idx: int,
    ambiguous_region: Tuple[int, int],
) -> pd.DataFrame:
    """Extract attention diagnostics for one sentence.

    Computes per-layer, per-head:
    - Attention entropy at the disambiguation word.
    - Attention mass from disambiguation word to the ambiguous verb region.
    - Average attention from disambiguation to all preceding words.

    Args:
        result: SentenceResult with word_attentions.
        disambiguation_idx: Word index of disambiguator.
        ambiguous_region: (start, end) word indices of the ambiguous region.

    Returns:
        Long-format DataFrame with attention diagnostics.
    """
    if result.word_attentions is None:
        return pd.DataFrame()

    region_start, region_end = ambiguous_region
    region_indices = list(range(region_start, region_end + 1))

    rows = []
    for layer_idx, attn_heads in sorted(result.word_attentions.items()):
        n_heads = attn_heads.shape[0]
        n_words = attn_heads.shape[1]

        if disambiguation_idx >= n_words:
            continue

        for h in range(n_heads):
            attn_matrix = attn_heads[h]
            disambig_attn = attn_matrix[disambiguation_idx]

            entropy = compute_attention_entropy(disambig_attn)
            mass_to_region = compute_attention_to_region(
                attn_matrix, disambiguation_idx,
                [i for i in region_indices if i < n_words],
            )

            rows.append(
                {
                    "item_id": result.item_id,
                    "model_name": result.model_name,
                    "model_family": result.model_family,
                    "structure_type": result.structure_type,
                    "condition": result.condition,
                    "layer": layer_idx,
                    "head": h,
                    "disambig_entropy": entropy,
                    "mass_to_ambig_region": mass_to_region,
                }
            )

    df = pd.DataFrame(rows)
    return df


def batch_extract_attention_summaries(
    results: List[SentenceResult],
    stimuli_lookup: Dict[Tuple[str, str], dict],
) -> pd.DataFrame:
    """Extract attention summaries for all results.

    Args:
        results: List of SentenceResults.
        stimuli_lookup: Maps (item_id, condition) -> stimulus dict with
            disambiguation_word_index, ambiguous_region_start, ambiguous_region_end.

    Returns:
        Combined DataFrame of attention diagnostics.
    """
    all_dfs = []
    for r in results:
        key = (r.item_id, r.condition)
        stim = stimuli_lookup.get(key)
        if stim is None:
            continue
        df = extract_attention_summary(
            r,
            disambiguation_idx=stim["disambiguation_word_index"],
            ambiguous_region=(stim["ambiguous_region_start"], stim["ambiguous_region_end"]),
        )
        if len(df) > 0:
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


def compute_attention_difference(
    ambig_attn_df: pd.DataFrame,
    control_attn_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute difference in attention metrics between ambiguous and control.

    Merges on (item_id, model_name, layer, head) and computes deltas.
    """
    merge_keys = ["item_id", "model_name", "layer", "head"]
    merged = ambig_attn_df.merge(
        control_attn_df,
        on=merge_keys,
        suffixes=("_ambig", "_control"),
    )
    merged["entropy_diff"] = (
        merged["disambig_entropy_ambig"] - merged["disambig_entropy_control"]
    )
    merged["mass_to_region_diff"] = (
        merged["mass_to_ambig_region_ambig"] - merged["mass_to_ambig_region_control"]
    )
    return merged
