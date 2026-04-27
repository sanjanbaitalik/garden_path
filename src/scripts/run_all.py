"""Run the full experiment pipeline end-to-end.

Usage:
    python -m src.scripts.run_all --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

PIPELINE_STEPS = [
    ("Validate dataset", [sys.executable, "-m", "src.scripts.validate_dataset", "--input", "{stimuli_path}"]),
    ("Run causal models", [sys.executable, "-m", "src.scripts.run_causal", "--config", "{config}"]),
    ("Run masked models", [sys.executable, "-m", "src.scripts.run_masked", "--config", "{config}"]),
    ("Run hidden-state analysis", [sys.executable, "-m", "src.scripts.run_hidden_state_analysis", "--config", "{config}"]),
    ("Run attention analysis", [sys.executable, "-m", "src.scripts.run_attention_analysis", "--config", "{config}"]),
    ("Aggregate results", [sys.executable, "-m", "src.scripts.aggregate_results", "--config", "{config}"]),
    ("Generate figures", [sys.executable, "-m", "src.scripts.make_figures", "--config", "{config}"]),
]


def main() -> None:
    """Run all pipeline steps in sequence."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Run the full experiment pipeline.")
    parser.add_argument("--config", "-c", required=True, help="Experiment config YAML.")
    parser.add_argument(
        "--skip", nargs="*", type=int, default=[],
        help="Step numbers (0-indexed) to skip.",
    )
    args = parser.parse_args()

    config_path = str(Path(args.config).resolve())

    # Read stimuli path from config for validation step
    from src.utils.io import load_config, resolve_path
    cfg = load_config(args.config)
    stimuli_path = str(resolve_path(cfg, "stimuli_path"))

    for i, (name, cmd_template) in enumerate(PIPELINE_STEPS):
        if i in args.skip:
            logger.info("SKIPPING step %d: %s", i, name)
            continue

        logger.info("=" * 60)
        logger.info("STEP %d: %s", i, name)
        logger.info("=" * 60)

        cmd = [
            part.format(config=config_path, stimuli_path=stimuli_path)
            for part in cmd_template
        ]

        result = subprocess.run(cmd, cwd=str(Path(config_path).parent.parent))
        if result.returncode != 0:
            logger.error("Step %d (%s) FAILED with return code %d", i, name, result.returncode)
            sys.exit(result.returncode)

        logger.info("Step %d (%s) completed successfully.", i, name)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
