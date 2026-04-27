"""Run hidden-state analysis on cached model outputs.

Usage:
    python -m src.scripts.run_hidden_state_analysis --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

from src.analysis.hidden_states import batch_compute_hidden_state_distances
from src.models.base import SentenceResult
from src.utils.io import ensure_dir, load_config, save_csv
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Compute hidden-state distance metrics from cached results."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Run hidden-state analysis.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    from src.utils.io import resolve_path
    tables_dir = Path(resolve_path(cfg, "tables_dir"))
    caches_dir = Path(resolve_path(cfg, "caches_dir"))
    ensure_dir(tables_dir)

    all_results: list[SentenceResult] = []

    # Load cached results
    for cache_file in sorted(caches_dir.glob("*_all_results.pkl")):
        logger.info("Loading cached results: %s", cache_file.name)
        with open(cache_file, "rb") as f:
            results = pickle.load(f)
        all_results.extend(results)

    if not all_results:
        logger.warning("No cached results found in %s. Run model scoring first.", caches_dir)
        return

    # Filter to results with hidden states
    hs_results = [r for r in all_results if r.word_hidden_states is not None]
    logger.info("Processing %d results with hidden states", len(hs_results))

    if not hs_results:
        logger.warning("No results have hidden states. Check extract_hidden_states config.")
        return

    # Compute distances
    hs_dist_df = batch_compute_hidden_state_distances(hs_results)

    if len(hs_dist_df) > 0:
        save_csv(hs_dist_df, tables_dir / "hidden_state_distances.csv")
        logger.info("Hidden-state analysis complete.")
    else:
        logger.warning("No hidden-state distance data produced.")


if __name__ == "__main__":
    main()
