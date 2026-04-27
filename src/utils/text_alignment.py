"""Word ↔ subword alignment utilities.

Maps between whitespace-delimited word positions and model-specific
subword token positions.  Supports GPT-2 / RoBERTa-style and BERT-style
tokenisers via the Hugging Face ``tokenizers`` offset mapping.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


@dataclass
class AlignmentMap:
    """Bidirectional mapping between words and subword tokens.

    Attributes:
        words: List of whitespace-delimited words.
        tokens: List of subword token strings.
        token_ids: List of token IDs.
        word_to_tokens: word_index -> list of token indices.
        token_to_word: token_index -> word_index (or -1 for specials).
    """

    words: List[str]
    tokens: List[str]
    token_ids: List[int]
    word_to_tokens: Dict[int, List[int]] = field(default_factory=dict)
    token_to_word: Dict[int, int] = field(default_factory=dict)


def align_words_to_tokens(
    sentence: str,
    tokenizer: PreTrainedTokenizerBase,
    add_special_tokens: bool = True,
) -> AlignmentMap:
    """Build an alignment map between whitespace words and subword tokens.

    Uses the tokenizer's ``return_offsets_mapping`` to associate each
    subword piece with its source character span, then maps those spans
    to whitespace-delimited word indices.

    Args:
        sentence: Raw input sentence (whitespace-delimited).
        tokenizer: A Hugging Face tokenizer.
        add_special_tokens: Whether to include [CLS]/[SEP]/BOS/EOS tokens.

    Returns:
        An ``AlignmentMap`` with full bidirectional mapping.
    """
    words = sentence.split()

    # Build character-span → word-index lookup
    word_char_spans: List[Tuple[int, int]] = []
    offset = 0
    for w in words:
        start = sentence.index(w, offset)
        end = start + len(w)
        word_char_spans.append((start, end))
        offset = end

    enc = tokenizer(
        sentence,
        add_special_tokens=add_special_tokens,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    token_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]
    tokens: List[str] = tokenizer.convert_ids_to_tokens(token_ids)

    word_to_tokens: Dict[int, List[int]] = {i: [] for i in range(len(words))}
    token_to_word: Dict[int, int] = {}

    for tok_idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == 0 and tok_end == 0:
            # Special token ([CLS], [SEP], <s>, etc.)
            token_to_word[tok_idx] = -1
            continue
        # Find the word whose char span overlaps this token
        matched = False
        for w_idx, (w_start, w_end) in enumerate(word_char_spans):
            if tok_start >= w_start and tok_end <= w_end:
                word_to_tokens[w_idx].append(tok_idx)
                token_to_word[tok_idx] = w_idx
                matched = True
                break
        if not matched:
            # Fallback: assign to the word with greatest overlap
            best_w = -1
            best_overlap = 0
            for w_idx, (w_start, w_end) in enumerate(word_char_spans):
                overlap = max(0, min(tok_end, w_end) - max(tok_start, w_start))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_w = w_idx
            word_to_tokens.setdefault(best_w, []).append(tok_idx)
            token_to_word[tok_idx] = best_w

    return AlignmentMap(
        words=words,
        tokens=tokens,
        token_ids=token_ids,
        word_to_tokens=word_to_tokens,
        token_to_word=token_to_word,
    )


def aggregate_subword_scores(
    alignment: AlignmentMap,
    token_scores: np.ndarray,
    method: str = "sum",
) -> np.ndarray:
    """Aggregate per-token scores to per-word scores.

    Args:
        alignment: Output of ``align_words_to_tokens``.
        token_scores: 1-D array of scores, one per token (including specials).
        method: ``sum`` | ``mean`` | ``first`` | ``last``.

    Returns:
        1-D array of length ``len(alignment.words)``.
    """
    n_words = len(alignment.words)
    word_scores = np.zeros(n_words, dtype=np.float64)

    for w_idx in range(n_words):
        tok_indices = alignment.word_to_tokens.get(w_idx, [])
        if not tok_indices:
            word_scores[w_idx] = 0.0
            continue
        vals = token_scores[tok_indices]
        if method == "sum":
            word_scores[w_idx] = vals.sum()
        elif method == "mean":
            word_scores[w_idx] = vals.mean()
        elif method == "first":
            word_scores[w_idx] = vals[0]
        elif method == "last":
            word_scores[w_idx] = vals[-1]
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    return word_scores


def aggregate_subword_states(
    alignment: AlignmentMap,
    token_states: np.ndarray,
    method: str = "mean",
) -> np.ndarray:
    """Aggregate per-token hidden states to per-word hidden states.

    Args:
        alignment: Output of ``align_words_to_tokens``.
        token_states: 2-D array of shape ``(n_tokens, hidden_dim)``.
        method: ``mean`` | ``first`` | ``last``.

    Returns:
        2-D array of shape ``(n_words, hidden_dim)``.
    """
    n_words = len(alignment.words)
    hidden_dim = token_states.shape[1]
    word_states = np.zeros((n_words, hidden_dim), dtype=np.float64)

    for w_idx in range(n_words):
        tok_indices = alignment.word_to_tokens.get(w_idx, [])
        if not tok_indices:
            continue
        states = token_states[tok_indices]
        if method == "mean":
            word_states[w_idx] = states.mean(axis=0)
        elif method == "first":
            word_states[w_idx] = states[0]
        elif method == "last":
            word_states[w_idx] = states[-1]
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    return word_states
