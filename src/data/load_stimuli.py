"""Load stimulus data from CSV or JSONL files."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd

from src.data.schema import StimulusDataset, StimulusItem

logger = logging.getLogger(__name__)


def load_stimuli(path: str | Path) -> StimulusDataset:
    """Load stimuli from a CSV or JSONL file and validate them.

    Args:
        path: Path to the stimulus file.

    Returns:
        A validated ``StimulusDataset``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Stimulus file not found: {path}")

    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix in (".jsonl", ".json"):
        df = pd.read_json(path, lines=path.suffix == ".jsonl")
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}. Use .csv or .jsonl")

    items: List[StimulusItem] = []
    errors: List[str] = []

    for idx, row in df.iterrows():
        try:
            d = row.to_dict()
            # Replace NaN with None for optional string fields
            for key in ("notes", "source"):
                if key in d and pd.isna(d[key]):
                    d[key] = None
            item = StimulusItem(**d)
            items.append(item)
        except Exception as e:
            errors.append(f"Row {idx}: {e}")

    if errors:
        for err in errors:
            logger.error(err)
        raise ValueError(
            f"Failed to parse {len(errors)} stimulus rows. "
            "See log for details."
        )

    dataset = StimulusDataset(items=items)
    logger.info(
        "Loaded %d stimuli (%d unique items, types: %s)",
        len(items),
        len(set(it.item_id for it in items)),
        ", ".join(dataset.get_structure_types()),
    )
    return dataset


def stimuli_to_dataframe(dataset: StimulusDataset) -> pd.DataFrame:
    """Convert a StimulusDataset to a DataFrame."""
    return pd.DataFrame([it.model_dump() for it in dataset.items])
