"""Run causal LM scoring on garden-path stimuli.

Usage:
    python -m src.scripts.run_causal --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

from tqdm import tqdm

from src.analysis.surprisal import add_disambiguator_flag, results_to_surprisal_df
from src.data.load_stimuli import load_stimuli, stimuli_to_dataframe
from src.models.base import SentenceResult
from src.models.causal_runner import CausalRunner
from src.models.hf_utils import load_causal_model, resolve_device
from src.utils.io import ensure_dir, get_models_from_config, load_config, save_csv
from src.utils.logging_utils import setup_logging
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def main() -> None:
    """Run causal LM inference on all stimuli."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Run causal LM scoring.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = resolve_device(cfg.get("device", "auto"))

    # Load stimuli
    from src.utils.io import resolve_path
    stimuli_path = resolve_path(cfg, "stimuli_path")
    dataset = load_stimuli(stimuli_path)
    stimuli_df = stimuli_to_dataframe(dataset)

    # Output dirs
    tables_dir = Path(resolve_path(cfg, "tables_dir"))
    caches_dir = Path(resolve_path(cfg, "caches_dir"))
    ensure_dir(tables_dir)
    ensure_dir(caches_dir)

    # Get models to run
    selection = cfg.get("run_causal", [])
    models = get_models_from_config(cfg, "causal", selection if selection else None)

    if not models:
        logger.warning("No causal models selected. Check config.")
        return

    all_results: list[SentenceResult] = []

    for model_cfg in models:
        model_name = model_cfg["name"]
        hf_name = model_cfg["hf_name"]

        # Check cache
        cache_path = caches_dir / f"causal_{model_name}_results.pkl"
        if cache_path.exists():
            logger.info("Loading cached results for %s", model_name)
            with open(cache_path, "rb") as f:
                results = pickle.load(f)
            all_results.extend(results)
            continue

        logger.info("Processing causal model: %s (%s)", model_name, hf_name)
        model, tokenizer = load_causal_model(
            hf_name, device, cfg.get("max_seq_length", 128)
        )

        runner = CausalRunner(
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            device=device,
            extract_hidden_states=cfg.get("extract_hidden_states", True),
            hidden_layers=cfg.get("hidden_layers", "all"),
            extract_attention=cfg.get("extract_attention", False),
        )

        results = []
        for item in tqdm(dataset.items, desc=f"Causal: {model_name}"):
            result = runner.process_sentence(item)
            results.append(result)

        # Cache results
        with open(cache_path, "wb") as f:
            pickle.dump(results, f)
        logger.info("Cached results -> %s", cache_path)

        all_results.extend(results)

        # Free model memory
        del model, tokenizer, runner
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Build surprisal DataFrame
    surprisal_df = results_to_surprisal_df(all_results, metric_name="surprisal")
    surprisal_df = add_disambiguator_flag(surprisal_df, stimuli_df)

    save_csv(surprisal_df, tables_dir / "causal_surprisal.csv")

    # Also cache full results for downstream analyses
    with open(caches_dir / "causal_all_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    logger.info("Causal scoring complete. Results saved to %s", tables_dir)


if __name__ == "__main__":
    main()
