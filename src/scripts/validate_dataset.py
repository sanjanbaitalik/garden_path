"""Validate a garden-path stimulus dataset.

Usage:
    python -m src.scripts.validate_dataset --input data/raw/garden_path_stimuli.csv
"""
from __future__ import annotations

import argparse
import sys

from src.data.load_stimuli import load_stimuli
from src.data.validate_stimuli import print_validation_report, validate_dataset
from src.utils.logging_utils import setup_logging


def main() -> None:
    """Entry point for dataset validation."""
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Validate a garden-path stimulus dataset."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to stimulus CSV or JSONL file.",
    )
    args = parser.parse_args()

    dataset = load_stimuli(args.input)
    is_valid, errors = validate_dataset(dataset)
    report = print_validation_report(is_valid, errors, dataset)
    print(report)

    if not is_valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
