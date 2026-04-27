"""Base interface for model runners."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.schema import StimulusItem
from src.utils.text_alignment import AlignmentMap

logger = logging.getLogger(__name__)


@dataclass
class SentenceResult:
    """Container for all outputs from processing one sentence."""

    item_id: str
    model_name: str
    model_family: str
    condition: str
    structure_type: str
    sentence: str
    words: List[str] = field(default_factory=list)
    alignment: Optional[AlignmentMap] = None
    # Per-word surprisal / pseudo-surprisal
    word_surprisals: Optional[np.ndarray] = None
    # Per-token log probs (raw)
    token_log_probs: Optional[np.ndarray] = None
    # Hidden states: dict layer_idx -> (n_words, hidden_dim)
    word_hidden_states: Optional[Dict[int, np.ndarray]] = None
    # Attention: dict layer_idx -> (n_heads, n_words, n_words)
    word_attentions: Optional[Dict[int, np.ndarray]] = None


class BaseRunner(ABC):
    """Abstract base class for model runners."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        model_name: str,
        model_family: str,
        device: torch.device,
        extract_hidden_states: bool = True,
        hidden_layers: str | List[int] = "all",
        extract_attention: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.model_family = model_family
        self.device = device
        self.extract_hidden_states = extract_hidden_states
        self.hidden_layers = hidden_layers
        self.extract_attention = extract_attention

    @abstractmethod
    def process_sentence(self, item: StimulusItem) -> SentenceResult:
        """Process a single stimulus item and return results."""
        ...

    def process_dataset(self, items: List[StimulusItem]) -> List[SentenceResult]:
        """Process a list of stimulus items."""
        results = []
        for item in items:
            result = self.process_sentence(item)
            results.append(result)
        return results

    def _select_layers(self, n_layers: int) -> List[int]:
        """Determine which layer indices to extract."""
        if self.hidden_layers == "all":
            return list(range(n_layers))
        elif self.hidden_layers == "last":
            return [n_layers - 1]
        elif isinstance(self.hidden_layers, list):
            return [l for l in self.hidden_layers if l < n_layers]
        return list(range(n_layers))
