"""Tests for dataset validation."""
from __future__ import annotations

import pytest

from src.data.schema import StimulusDataset, StimulusItem
from src.data.validate_stimuli import validate_dataset


def _make_item(**overrides) -> StimulusItem:
    """Create a StimulusItem with sensible defaults."""
    defaults = {
        "item_id": "test_01",
        "structure_type": "NP/Z",
        "condition": "ambiguous",
        "sentence": "While the man hunted the deer ran into the woods",
        "disambiguation_word": "ran",
        "disambiguation_word_index": 6,
        "ambiguous_region_start": 3,
        "ambiguous_region_end": 5,
    }
    defaults.update(overrides)
    return StimulusItem(**defaults)


class TestValidation:
    """Tests for dataset validation logic."""

    def test_valid_dataset(self):
        """A well-formed dataset should pass validation."""
        items = [
            _make_item(condition="ambiguous"),
            _make_item(condition="unambiguous"),
        ]
        dataset = StimulusDataset(items=items)
        is_valid, errors = validate_dataset(dataset)
        assert is_valid
        assert len(errors) == 0

    def test_duplicate_item_condition(self):
        """Duplicate (item_id, condition) should fail."""
        items = [
            _make_item(condition="ambiguous"),
            _make_item(condition="ambiguous"),
        ]
        dataset = StimulusDataset(items=items)
        is_valid, errors = validate_dataset(dataset)
        assert not is_valid
        assert any("Duplicate" in e for e in errors)

    def test_missing_ambiguous_condition(self):
        """An item without 'ambiguous' condition should fail."""
        items = [
            _make_item(item_id="a", condition="unambiguous"),
        ]
        dataset = StimulusDataset(items=items)
        is_valid, errors = validate_dataset(dataset)
        assert not is_valid
        assert any("missing 'ambiguous'" in e for e in errors)

    def test_wrong_disambiguation_word(self):
        """Disambiguation word mismatch should fail."""
        items = [
            _make_item(
                condition="ambiguous",
                disambiguation_word="walked",  # wrong word
            ),
            _make_item(condition="unambiguous"),
        ]
        dataset = StimulusDataset(items=items)
        is_valid, errors = validate_dataset(dataset)
        assert not is_valid
        assert any("disambiguation_word" in e for e in errors)

    def test_out_of_range_index(self):
        """Out-of-range disambiguation index should fail."""
        items = [
            _make_item(
                condition="ambiguous",
                disambiguation_word_index=50,
            ),
            _make_item(condition="unambiguous"),
        ]
        dataset = StimulusDataset(items=items)
        is_valid, errors = validate_dataset(dataset)
        assert not is_valid

    def test_invalid_structure_type(self):
        """Invalid structure type should raise during construction."""
        with pytest.raises(Exception):
            _make_item(structure_type="INVALID")
