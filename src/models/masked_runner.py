"""Masked LM runner – pseudo-log-likelihood (PLL) scoring.

Important: masked LMs are NOT true incremental models.  This module scores
sentences using the mask-one-token-at-a-time procedure to compute pseudo-
log-likelihoods, following Salazar et al. (2020).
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


class MaskedRunner(BaseRunner):
    """Runner for masked language models using pseudo-log-likelihood."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        model_name: str,
        device: torch.device,
        batch_size: int = 8,
        extract_hidden_states: bool = True,
        hidden_layers: str | List[int] = "all",
        extract_attention: bool = False,
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            model_family="masked",
            device=device,
            extract_hidden_states=extract_hidden_states,
            hidden_layers=hidden_layers,
            extract_attention=extract_attention,
        )
        self.batch_size = batch_size
        self.mask_token_id = tokenizer.mask_token_id

    @torch.no_grad()
    def process_sentence(self, item: StimulusItem) -> SentenceResult:
        """Score a sentence using pseudo-log-likelihood.

        For each (non-special) token position, mask that token and compute
        log P(original_token | context_with_mask).

        Also extracts hidden states and attentions from a single
        *unmasked* forward pass (for representational analyses).
        """
        alignment = align_words_to_tokens(
            item.sentence, self.tokenizer, add_special_tokens=True
        )

        # ── PLL scoring ───────────────────────────────────────────
        token_log_probs = self._compute_pll(alignment)

        # Pseudo-surprisal: −log_prob / ln2
        token_pseudo_surprisals = -token_log_probs / np.log(2)

        # Aggregate to word level
        word_pseudo_surprisals = aggregate_subword_scores(
            alignment, token_pseudo_surprisals, method="sum"
        )

        result = SentenceResult(
            item_id=item.item_id,
            model_name=self.model_name,
            model_family="masked",
            condition=item.condition,
            structure_type=item.structure_type,
            sentence=item.sentence,
            words=alignment.words,
            alignment=alignment,
            word_surprisals=word_pseudo_surprisals,
            token_log_probs=token_log_probs,
        )

        # ── Hidden states and attentions from unmasked pass ────────
        input_ids = torch.tensor([alignment.token_ids], device=self.device)
        outputs = self.model(
            input_ids,
            output_hidden_states=self.extract_hidden_states,
            output_attentions=self.extract_attention,
        )

        if self.extract_hidden_states and outputs.hidden_states is not None:
            all_hidden = outputs.hidden_states
            n_layers = len(all_hidden)
            layers_to_extract = self._select_layers(n_layers)
            word_hs: Dict[int, np.ndarray] = {}
            for layer_idx in layers_to_extract:
                hs = all_hidden[layer_idx][0].cpu().numpy()
                word_hs[layer_idx] = aggregate_subword_states(
                    alignment, hs, method="mean"
                )
            result.word_hidden_states = word_hs

        if self.extract_attention and outputs.attentions is not None:
            all_attn = outputs.attentions
            n_layers = len(all_attn)
            layers_to_extract = self._select_layers(n_layers)
            word_attn: Dict[int, np.ndarray] = {}
            for layer_idx in layers_to_extract:
                attn = all_attn[layer_idx][0].cpu().numpy()
                word_attn[layer_idx] = _aggregate_attention_to_words(
                    alignment, attn
                )
            result.word_attentions = word_attn

        return result

    def _compute_pll(self, alignment: AlignmentMap) -> np.ndarray:
        """Compute token-level pseudo-log-likelihoods by masking one at a time.

        Batches the masking operations for efficiency.
        """
        original_ids = alignment.token_ids
        n_tokens = len(original_ids)

        # Identify non-special token positions to mask
        positions_to_mask = [
            i for i in range(n_tokens) if alignment.token_to_word.get(i, -1) >= 0
        ]

        token_log_probs = np.zeros(n_tokens, dtype=np.float64)

        # Process in batches
        for batch_start in range(0, len(positions_to_mask), self.batch_size):
            batch_positions = positions_to_mask[
                batch_start : batch_start + self.batch_size
            ]
            batch_size = len(batch_positions)

            # Create masked copies
            input_ids = torch.tensor(
                [original_ids] * batch_size, device=self.device
            )
            for b, pos in enumerate(batch_positions):
                input_ids[b, pos] = self.mask_token_id

            outputs = self.model(input_ids)
            logits = outputs.logits  # (batch, seq, vocab)
            log_probs = F.log_softmax(logits, dim=-1)

            for b, pos in enumerate(batch_positions):
                token_log_probs[pos] = float(
                    log_probs[b, pos, original_ids[pos]]
                )

        return token_log_probs


def _aggregate_attention_to_words(
    alignment: AlignmentMap,
    attn: np.ndarray,
) -> np.ndarray:
    """Aggregate token-level attention to word-level (same as in causal_runner)."""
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
