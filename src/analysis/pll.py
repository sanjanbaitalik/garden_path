"""Pseudo-log-likelihood analysis for masked LMs.

Re-uses the surprisal DataFrame builder but with different naming to
keep masked-LM metrics clearly separated from causal surprisal.
"""
from __future__ import annotations

import logging
from typing import List

import pandas as pd

from src.analysis.surprisal import (
    add_disambiguator_flag,
    compute_disambiguation_spike,
    results_to_surprisal_df,
)
from src.models.base import SentenceResult

logger = logging.getLogger(__name__)


def results_to_pll_df(results: List[SentenceResult]) -> pd.DataFrame:
    """Convert masked-LM results to a pseudo-surprisal DataFrame.

    The column is called ``pseudo_surprisal`` (not ``surprisal``)
    to maintain separation from causal metrics.
    """
    return results_to_surprisal_df(results, metric_name="pseudo_surprisal")


def compute_pll_disambiguation_spike(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Disambiguation spike under PLL."""
    return compute_disambiguation_spike(df, metric_col="pseudo_surprisal")


def compute_sentence_pll(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total sentence-level pseudo-log-likelihood.

    Returns one row per (item_id, model_name, condition) with
    sentence_pll = −sum(pseudo_surprisal) (in bits).
    """
    grouped = (
        df.groupby(["item_id", "model_name", "model_family",
                     "structure_type", "condition"])
        .agg(sentence_pll=("pseudo_surprisal", lambda x: -x.sum()))
        .reset_index()
    )
    logger.info("Sentence PLL table: %d rows", len(grouped))
    return grouped


def compute_local_pll_window(
    df: pd.DataFrame,
    stimuli_df: pd.DataFrame,
    window_before: int = 2,
    window_after: int = 3,
) -> pd.DataFrame:
    """Extract PLL scores in a window around the disambiguation word.

    Returns rows for positions [disambig - window_before, disambig + window_after].
    """
    lookup = {}
    for _, row in stimuli_df.iterrows():
        key = (str(row["item_id"]), str(row["condition"]))
        lookup[key] = int(row["disambiguation_word_index"])

    rows = []
    for (item_id, model_name, condition), group in df.groupby(
        ["item_id", "model_name", "condition"]
    ):
        dis_idx = lookup.get((str(item_id), str(condition)))
        if dis_idx is None:
            continue
        start = max(0, dis_idx - window_before)
        end = dis_idx + window_after + 1
        window = group[
            (group["word_index"] >= start) & (group["word_index"] < end)
        ].copy()
        window["relative_position"] = window["word_index"] - dis_idx
        rows.append(window)

    if not rows:
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    logger.info("Local PLL window: %d rows", len(result))
    return result
