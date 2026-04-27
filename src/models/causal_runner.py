"""Causal (autoregressive) LM runner.

Feeds a sentence through a causal LM, extracts next-token log probabilities,
and aligns them back to word-level surprisals.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.schema import StimulusItem
from src.models.base import BaseRunner, SentenceResult
from src.utils.text_alignment import (
    AlignmentMap,
    aggregate_subword_scores,
    aggregate_subword_states,
    align_words_to_tokens,
)

logger = logging.getLogger(__name__)


class CausalRunner(BaseRunner):
    """Runner for autoregressive (causal) language models."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        model_name: str,
        device: torch.device,
        extract_hidden_states: bool = True,
        hidden_layers: str | List[int] = "all",
        extract_attention: bool = False,
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            model_family="causal",
            device=device,
            extract_hidden_states=extract_hidden_states,
            hidden_layers=hidden_layers,
            extract_attention=extract_attention,
        )

    @torch.no_grad()
    def process_sentence(self, item: StimulusItem) -> SentenceResult:
        """Score a single sentence with the causal LM.

        For a causal LM with tokens t_0, t_1, ..., t_{N-1}, the model
        predicts P(t_i | t_0, ..., t_{i-1}).  We compute:

        - token_log_prob[i] = log P(t_i | t_0..t_{i-1})  for i >= 1
        - token_log_prob[0] = 0 (no prediction for the first token)

        These are then aggregated to word-level surprisals via the
        alignment map.
        """
        alignment = align_words_to_tokens(
            item.sentence, self.tokenizer, add_special_tokens=False
        )

        input_ids = torch.tensor([alignment.token_ids], device=self.device)

        outputs = self.model(
            input_ids,
            output_hidden_states=self.extract_hidden_states,
            output_attentions=self.extract_attention,
        )

        # ── Token log-probabilities ────────────────────────────────
        logits = outputs.logits[0]  # (seq_len, vocab_size)
        log_probs_all = F.log_softmax(logits, dim=-1)  # (seq_len, vocab)

        n_tokens = len(alignment.token_ids)
        token_log_probs = np.zeros(n_tokens, dtype=np.float64)
        # logits[i] predicts token at position i+1
        for i in range(1, n_tokens):
            token_log_probs[i] = float(log_probs_all[i - 1, alignment.token_ids[i]])

        # Surprisal = −log_prob (in nats; divide by ln2 for bits)
        token_surprisals = -token_log_probs / np.log(2)

        # Aggregate to word level (sum subword surprisals)
        word_surprisals = aggregate_subword_scores(
            alignment, token_surprisals, method="sum"
        )

        result = SentenceResult(
            item_id=item.item_id,
            model_name=self.model_name,
            model_family="causal",
            condition=item.condition,
            structure_type=item.structure_type,
            sentence=item.sentence,
            words=alignment.words,
            alignment=alignment,
            word_surprisals=word_surprisals,
            token_log_probs=token_log_probs,
        )

        # ── Hidden states ──────────────────────────────────────────
        if self.extract_hidden_states and outputs.hidden_states is not None:
            all_hidden = outputs.hidden_states  # tuple of (1, seq, hidden)
            n_layers = len(all_hidden)
            layers_to_extract = self._select_layers(n_layers)
            word_hs: Dict[int, np.ndarray] = {}
            for layer_idx in layers_to_extract:
                hs = all_hidden[layer_idx][0].cpu().numpy()  # (seq, hidden)
                word_hs[layer_idx] = aggregate_subword_states(
                    alignment, hs, method="mean"
                )
            result.word_hidden_states = word_hs

        # ── Attentions ─────────────────────────────────────────────
        if self.extract_attention and outputs.attentions is not None:
            all_attn = outputs.attentions  # tuple of (1, heads, seq, seq)
            n_layers = len(all_attn)
            layers_to_extract = self._select_layers(n_layers)
            word_attn: Dict[int, np.ndarray] = {}
            for layer_idx in layers_to_extract:
                attn = all_attn[layer_idx][0].cpu().numpy()  # (heads, seq, seq)
                word_attn[layer_idx] = _aggregate_attention_to_words(
                    alignment, attn
                )
            result.word_attentions = word_attn

        return result


def _aggregate_attention_to_words(
    alignment: AlignmentMap,
    attn: np.ndarray,
) -> np.ndarray:
    """Aggregate token-level attention to word-level attention.

    For each word pair (w_i, w_j), the word-level attention is the sum of
    attention weights from all subword tokens of w_i to all subword tokens
    of w_j.

    Args:
        alignment: Word-token alignment map.
        attn: Token-level attention of shape ``(n_heads, n_tokens, n_tokens)``.

    Returns:
        Word-level attention of shape ``(n_heads, n_words, n_words)``.
    """
    n_heads = attn.shape[0]
    n_words = len(alignment.words)
    word_attn = np.zeros((n_heads, n_words, n_words), dtype=np.float64)

    for w_i in range(n_words):
        toks_i = alignment.word_to_tokens.get(w_i, [])
        for w_j in range(n_words):
            toks_j = alignment.word_to_tokens.get(w_j, [])
            if toks_i and toks_j:
                for h in range(n_heads):
                    word_attn[h, w_i, w_j] = attn[
                        h, np.ix_(toks_i, toks_j)
                    ].sum() / len(toks_i)

    return word_attn
