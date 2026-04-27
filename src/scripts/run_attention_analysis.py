"""Run attention analysis on cached model outputs.

Usage:
    python -m src.scripts.run_attention_analysis --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

from src.analysis.attention import batch_extract_attention_summaries
from src.data.load_stimuli import load_stimuli, stimuli_to_dataframe
from src.models.base import SentenceResult
from src.utils.io import ensure_dir, load_config, save_csv
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Compute attention diagnostics from cached results."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Run attention analysis.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    from src.utils.io import resolve_path
    tables_dir = Path(resolve_path(cfg, "tables_dir"))
    caches_dir = Path(resolve_path(cfg, "caches_dir"))
    ensure_dir(tables_dir)

    # Load stimuli for region info
    stimuli_path = resolve_path(cfg, "stimuli_path")
    dataset = load_stimuli(stimuli_path)
    stimuli_df = stimuli_to_dataframe(dataset)

    # Build stimuli lookup
    stimuli_lookup: Dict[Tuple[str, str], dict] = {}
    for _, row in stimuli_df.iterrows():
        key = (str(row["item_id"]), str(row["condition"]))
        stimuli_lookup[key] = row.to_dict()

    all_results: list[SentenceResult] = []

    for cache_file in sorted(caches_dir.glob("*_all_results.pkl")):
        logger.info("Loading cached results: %s", cache_file.name)
        with open(cache_file, "rb") as f:
            results = pickle.load(f)
        all_results.extend(results)

    if not all_results:
        logger.warning("No cached results found. Run model scoring first.")
        return

    # Filter to results with attention
    attn_results = [r for r in all_results if r.word_attentions is not None]
    logger.info("Processing %d results with attention data", len(attn_results))

    if not attn_results:
        logger.warning("No results have attention data. Check extract_attention config.")
        return

    # Extract attention summaries
    attn_df = batch_extract_attention_summaries(attn_results, stimuli_lookup)

    if len(attn_df) > 0:
        save_csv(attn_df, tables_dir / "attention_summary.csv")
        logger.info("Attention analysis complete.")
    else:
        logger.warning("No attention data produced.")


if __name__ == "__main__":
    main()
