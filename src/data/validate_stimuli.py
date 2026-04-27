"""Validation utilities for garden-path stimulus datasets."""
from __future__ import annotations

import logging
from collections import Counter
from typing import List, Tuple

from src.data.schema import StimulusDataset, VALID_CONDITIONS, VALID_STRUCTURE_TYPES

logger = logging.getLogger(__name__)


def validate_dataset(dataset: StimulusDataset) -> Tuple[bool, List[str]]:
    """Run all validation checks on a stimulus dataset.

    Returns:
        (is_valid, list_of_error_messages)
    """
    errors: List[str] = []

    errors.extend(_check_duplicate_ids(dataset))
    errors.extend(_check_disambiguation_words(dataset))
    errors.extend(_check_conditions_per_item(dataset))
    errors.extend(_check_region_indices(dataset))

    is_valid = len(errors) == 0
    if is_valid:
        logger.info("Dataset validation passed (%d items).", len(dataset.items))
    else:
        for err in errors:
            logger.error("Validation error: %s", err)
        logger.error("Dataset validation FAILED with %d errors.", len(errors))

    return is_valid, errors


def _check_duplicate_ids(dataset: StimulusDataset) -> List[str]:
    """Check for duplicate (item_id, condition) pairs."""
    errors: List[str] = []
    seen = Counter()
    for it in dataset.items:
        key = (it.item_id, it.condition)
        seen[key] += 1
    for key, count in seen.items():
        if count > 1:
            errors.append(
                f"Duplicate (item_id, condition) pair: {key} appears {count} times."
            )
    return errors


def _check_disambiguation_words(dataset: StimulusDataset) -> List[str]:
    """Check that disambiguation_word is found at the annotated index."""
    errors: List[str] = []
    for it in dataset.items:
        if not it.validate_disambiguation_word():
            words = it.sentence.split()
            actual = words[it.disambiguation_word_index] if it.disambiguation_word_index < len(words) else "<OOB>"
            errors.append(
                f"Item {it.item_id} ({it.condition}): "
                f"disambiguation_word '{it.disambiguation_word}' not found at "
                f"index {it.disambiguation_word_index} "
                f"(found '{actual}' in '{it.sentence}')."
            )
    return errors


def _check_conditions_per_item(dataset: StimulusDataset) -> List[str]:
    """Warn if an item_id does not have at least an ambiguous and one control."""
    errors: List[str] = []
    item_conds: dict[str, set[str]] = {}
    for it in dataset.items:
        item_conds.setdefault(it.item_id, set()).add(it.condition)

    for item_id, conds in item_conds.items():
        if "ambiguous" not in conds:
            errors.append(
                f"Item {item_id}: missing 'ambiguous' condition (has: {conds})."
            )
        if len(conds) < 2:
            errors.append(
                f"Item {item_id}: only one condition ({conds}). "
                "Need at least ambiguous + one control."
            )
    return errors


def _check_region_indices(dataset: StimulusDataset) -> List[str]:
    """Check that ambiguous region and disambiguation indices are valid."""
    errors: List[str] = []
    for it in dataset.items:
        n_words = len(it.sentence.split())
        if it.ambiguous_region_start < 0 or it.ambiguous_region_start >= n_words:
            errors.append(
                f"Item {it.item_id} ({it.condition}): "
                f"ambiguous_region_start={it.ambiguous_region_start} out of range "
                f"(sentence has {n_words} words)."
            )
        if it.ambiguous_region_end < 0 or it.ambiguous_region_end >= n_words:
            errors.append(
                f"Item {it.item_id} ({it.condition}): "
                f"ambiguous_region_end={it.ambiguous_region_end} out of range."
            )
        if it.ambiguous_region_start > it.ambiguous_region_end:
            errors.append(
                f"Item {it.item_id} ({it.condition}): "
                f"ambiguous_region_start > ambiguous_region_end."
            )
        if it.disambiguation_word_index >= n_words:
            errors.append(
                f"Item {it.item_id} ({it.condition}): "
                f"disambiguation_word_index={it.disambiguation_word_index} "
                f">= sentence length {n_words}."
            )
    return errors


def print_validation_report(
    is_valid: bool, errors: List[str], dataset: StimulusDataset
) -> str:
    """Format a human-readable validation report."""
    lines = ["=" * 60, "Stimulus Dataset Validation Report", "=" * 60]
    lines.append(f"Total items:        {len(dataset.items)}")
    lines.append(f"Unique item IDs:    {len(set(it.item_id for it in dataset.items))}")
    lines.append(f"Structure types:    {', '.join(dataset.get_structure_types())}")

    cond_counts = Counter(it.condition for it in dataset.items)
    for c, n in sorted(cond_counts.items()):
        lines.append(f"  {c}: {n}")

    if is_valid:
        lines.append("\nResult: PASSED ✓")
    else:
        lines.append(f"\nResult: FAILED ✗ ({len(errors)} errors)")
        for err in errors:
            lines.append(f"  - {err}")

    lines.append("=" * 60)
    return "\n".join(lines)
