"""Pydantic schema for garden-path stimulus items."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, field_validator

VALID_STRUCTURE_TYPES = {"NP/Z", "NP/S", "MV/RR"}
VALID_CONDITIONS = {"ambiguous", "unambiguous", "negated", "blocked"}


class StimulusItem(BaseModel):
    """A single garden-path stimulus entry."""

    item_id: str
    structure_type: str
    condition: str
    sentence: str
    disambiguation_word: str
    disambiguation_word_index: int
    ambiguous_region_start: int
    ambiguous_region_end: int
    notes: Optional[str] = None
    source: Optional[str] = None

    @field_validator("structure_type")
    @classmethod
    def check_structure_type(cls, v: str) -> str:
        if v not in VALID_STRUCTURE_TYPES:
            raise ValueError(
                f"Invalid structure_type '{v}'. Must be one of {VALID_STRUCTURE_TYPES}"
            )
        return v

    @field_validator("condition")
    @classmethod
    def check_condition(cls, v: str) -> str:
        if v not in VALID_CONDITIONS:
            raise ValueError(
                f"Invalid condition '{v}'. Must be one of {VALID_CONDITIONS}"
            )
        return v

    @field_validator("disambiguation_word_index")
    @classmethod
    def check_disambiguation_index(cls, v: int) -> int:
        if v < 0:
            raise ValueError("disambiguation_word_index must be >= 0")
        return v

    def validate_disambiguation_word(self) -> bool:
        """Check that the disambiguation word matches the sentence at the given index."""
        words = self.sentence.split()
        if self.disambiguation_word_index >= len(words):
            return False
        return words[self.disambiguation_word_index].lower().startswith(
            self.disambiguation_word.lower()
        )


class StimulusDataset(BaseModel):
    """Container for a full stimulus dataset."""

    items: List[StimulusItem]

    def get_structure_types(self) -> List[str]:
        """Return unique structure types."""
        return sorted(set(it.structure_type for it in self.items))

    def get_item_ids(self) -> List[str]:
        """Return all item IDs."""
        return [it.item_id for it in self.items]

    def filter_by_structure(self, stype: str) -> List[StimulusItem]:
        """Return items matching a structure type."""
        return [it for it in self.items if it.structure_type == stype]

    def filter_by_condition(self, cond: str) -> List[StimulusItem]:
        """Return items matching a condition."""
        return [it for it in self.items if it.condition == cond]

    def get_paired_items(self, item_id: str) -> List[StimulusItem]:
        """Return all condition variants for a given item_id."""
        return [it for it in self.items if it.item_id == item_id]
