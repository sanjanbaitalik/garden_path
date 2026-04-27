"""Hugging Face model/tokenizer loading utilities."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve a device string to a torch.device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device_str)
    logger.info("Using device: %s", dev)
    return dev


def load_causal_model(
    hf_name: str,
    device: torch.device,
    max_seq_length: int = 128,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal (autoregressive) LM and its tokenizer.

    Returns:
        (model, tokenizer) — model already on device, in eval mode.
    """
    logger.info("Loading causal model: %s", hf_name)
    tokenizer = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        output_hidden_states=True,
        output_attentions=True,
    )
    model.eval()
    model.to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def load_masked_model(
    hf_name: str,
    device: torch.device,
    max_seq_length: int = 128,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a masked LM and its tokenizer.

    Returns:
        (model, tokenizer) — model already on device, in eval mode.
    """
    logger.info("Loading masked model: %s", hf_name)
    tokenizer = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(
        hf_name,
        output_hidden_states=True,
        output_attentions=True,
    )
    model.eval()
    model.to(device)
    return model, tokenizer
