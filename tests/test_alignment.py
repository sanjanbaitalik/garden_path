"""Tests for word/subword alignment utilities."""
from __future__ import annotations

import numpy as np
import pytest
from transformers import AutoTokenizer

from src.utils.text_alignment import (
    aggregate_subword_scores,
    aggregate_subword_states,
    align_words_to_tokens,
)


@pytest.fixture
def gpt2_tokenizer():
    """Load GPT-2 tokenizer."""
    return AutoTokenizer.from_pretrained("gpt2", use_fast=True)


@pytest.fixture
def bert_tokenizer():
    """Load BERT tokenizer."""
    return AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)


class TestAlignWordsToTokens:
    """Tests for align_words_to_tokens."""

    def test_simple_sentence_gpt2(self, gpt2_tokenizer):
        """Simple sentence should map correctly with GPT-2."""
        sentence = "The cat sat on the mat"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        assert alignment.words == ["The", "cat", "sat", "on", "the", "mat"]
        assert len(alignment.token_ids) > 0
        # Every word should have at least one token
        for w_idx in range(len(alignment.words)):
            assert len(alignment.word_to_tokens[w_idx]) >= 1

    def test_simple_sentence_bert(self, bert_tokenizer):
        """Simple sentence should map correctly with BERT."""
        sentence = "The cat sat on the mat"
        alignment = align_words_to_tokens(
            sentence, bert_tokenizer, add_special_tokens=True
        )
        assert alignment.words == ["The", "cat", "sat", "on", "the", "mat"]
        # BERT adds [CLS] and [SEP]
        assert alignment.token_to_word[0] == -1  # [CLS]
        assert alignment.token_to_word[len(alignment.token_ids) - 1] == -1  # [SEP]

    def test_subword_splitting(self, gpt2_tokenizer):
        """Words that split into multiple subwords should be handled."""
        sentence = "The unforgettable experience"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        assert alignment.words == ["The", "unforgettable", "experience"]
        # "unforgettable" likely splits into multiple subwords
        assert len(alignment.word_to_tokens[1]) >= 1

    def test_punctuation(self, gpt2_tokenizer):
        """Punctuation attached to words should be handled."""
        sentence = "Hello, world!"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        assert alignment.words == ["Hello,", "world!"]

    def test_all_tokens_assigned(self, gpt2_tokenizer):
        """Every non-special token should be assigned to a word."""
        sentence = "While the man hunted the deer ran into the woods"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        for tok_idx in range(len(alignment.token_ids)):
            assert tok_idx in alignment.token_to_word


class TestAggregateScores:
    """Tests for score aggregation."""

    def test_sum_aggregation(self, gpt2_tokenizer):
        """Sum aggregation should add subword scores."""
        sentence = "The cat sat"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        # Create fake scores
        n_tokens = len(alignment.token_ids)
        token_scores = np.ones(n_tokens)
        word_scores = aggregate_subword_scores(alignment, token_scores, method="sum")

        assert len(word_scores) == 3
        # Each word score = number of subword tokens for that word
        for w_idx in range(3):
            expected = len(alignment.word_to_tokens[w_idx])
            assert word_scores[w_idx] == pytest.approx(expected)

    def test_mean_aggregation(self, gpt2_tokenizer):
        """Mean aggregation should average subword scores."""
        sentence = "The cat"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        n_tokens = len(alignment.token_ids)
        token_scores = np.arange(n_tokens, dtype=np.float64)
        word_scores = aggregate_subword_scores(alignment, token_scores, method="mean")

        assert len(word_scores) == 2

    def test_state_aggregation(self, gpt2_tokenizer):
        """Hidden state aggregation should produce correct shape."""
        sentence = "The cat sat"
        alignment = align_words_to_tokens(
            sentence, gpt2_tokenizer, add_special_tokens=False
        )
        n_tokens = len(alignment.token_ids)
        hidden_dim = 64
        token_states = np.random.randn(n_tokens, hidden_dim)
        word_states = aggregate_subword_states(alignment, token_states, method="mean")

        assert word_states.shape == (3, hidden_dim)
