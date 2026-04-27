"""Surprisal computation and export for causal LMs.

Converts raw ``SentenceResult`` objects into per-word surprisal DataFrames.
"""
from __future__ import annotations

import logging
from typing import List

import pandas as pd

from src.models.base import SentenceResult

logger = logging.getLogger(__name__)


def results_to_surprisal_df(
    results: List[SentenceResult], metric_name: str = "surprisal"
) -> pd.DataFrame:
    """Convert a list of SentenceResults into a long-format surprisal DataFrame.

    Columns:
        item_id, model_name, model_family, structure_type, condition,
        word_index, word, surprisal, is_disambiguator.
    """
    rows = []
    for r in results:
        if r.word_surprisals is None:
            continue
        for w_idx, (word, surp) in enumerate(
            zip(r.words, r.word_surprisals)
        ):
            rows.append(
                {
                    "item_id": r.item_id,
                    "model_name": r.model_name,
                    "model_family": r.model_family,
                    "structure_type": r.structure_type,
                    "condition": r.condition,
                    "word_index": w_idx,
                    "word": word,
                    metric_name: float(surp),
                }
            )
    df = pd.DataFrame(rows)
    logger.info("Built %s DataFrame: %d rows", metric_name, len(df))
    return df


def add_disambiguator_flag(
    df: pd.DataFrame,
    stimuli_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add ``is_disambiguator`` boolean column based on stimulus annotations.

    Args:
        df: Surprisal DataFrame with item_id, condition, word_index.
        stimuli_df: Stimulus DataFrame with item_id, condition,
            disambiguation_word_index.

    Returns:
        The input DataFrame with an added ``is_disambiguator`` column.
    """
    lookup = {}
    for _, row in stimuli_df.iterrows():
        key = (str(row["item_id"]), str(row["condition"]))
        lookup[key] = int(row["disambiguation_word_index"])

    df = df.copy()
    df["is_disambiguator"] = df.apply(
        lambda r: r["word_index"]
        == lookup.get((str(r["item_id"]), str(r["condition"])), -1),
        axis=1,
    )
    return df


def compute_disambiguation_spike(
    df: pd.DataFrame,
    metric_col: str = "surprisal",
) -> pd.DataFrame:
    """Compute the disambiguation spike Δ = ambiguous − control.

    For each item_id × model_name, finds the surprisal at the
    disambiguation word in both the ambiguous and each control condition.

    Returns:
        DataFrame with columns: item_id, model_name, model_family,
        structure_type, control_condition, ambig_surprisal,
        control_surprisal, delta.
    """
    disambig = df[df["is_disambiguator"]].copy()

    ambig = disambig[disambig["condition"] == "ambiguous"]
    controls = disambig[disambig["condition"] != "ambiguous"]

    rows = []
    for _, a_row in ambig.iterrows():
        matching_controls = controls[
            (controls["item_id"] == a_row["item_id"])
            & (controls["model_name"] == a_row["model_name"])
        ]
        for _, c_row in matching_controls.iterrows():
            rows.append(
                {
                    "item_id": a_row["item_id"],
                    "model_name": a_row["model_name"],
                    "model_family": a_row["model_family"],
                    "structure_type": a_row["structure_type"],
                    "control_condition": c_row["condition"],
                    "ambig_surprisal": float(a_row[metric_col]),
                    "control_surprisal": float(c_row[metric_col]),
                    "delta": float(a_row[metric_col]) - float(c_row[metric_col]),
                }
            )

    result = pd.DataFrame(rows)
    logger.info("Disambiguation spike table: %d rows", len(result))
    return result
