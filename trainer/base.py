"""Shared utilities for training: model loading, LoRA, log-prob computation."""

import os
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from trainer.config import ModelConfig


def load_model_and_processor(config: ModelConfig):
    """Load VLM and processor, optionally apply LoRA and freeze vision encoder.

    Returns:
        (model, processor)
    """
    processor = AutoProcessor.from_pretrained(
        config.model_path,
        trust_remote_code=True,
    )

    dtype = getattr(torch, config.torch_dtype)
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }
    if config.device_map is not None:
        kwargs["device_map"] = config.device_map

    model = AutoModelForImageTextToText.from_pretrained(
        config.model_path,
        **kwargs,
    )

    # Freeze vision encoder
    if config.freeze_vision and hasattr(model, "visual"):
        for param in model.visual.parameters():
            param.requires_grad = False

    # Gradient checkpointing
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Apply LoRA
    if config.use_lora:
        lora_cfg = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    return model, processor


def create_reference_model(model):
    """Create a frozen copy of the model for KL divergence computation."""
    ref_model = type(model)(model.config)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    return ref_model


@torch.no_grad()
def compute_log_probs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities for the given sequence.

    Args:
        model: The language model (VLM).
        input_ids: Token IDs, shape ``(batch, seq_len)``.
        attention_mask: Attention mask.
        pixel_values: Vision encoder inputs (optional).
        image_grid_thw: Image grid dimensions (optional).

    Returns:
        Log-probs for each token (excluding the first one, which has no
        predecessor), shape ``(batch, seq_len - 1)``.
    """
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        return_dict=True,
    )
    logits = outputs.logits  # (batch, seq_len, vocab_size)
    log_probs = F.log_softmax(logits, dim=-1)

    # Shift by one: we want log_prob of token t given tokens <t
    # logits[:, :-1, :] corresponds to predictions for tokens[:, 1:]
    target_ids = input_ids[:, 1:].unsqueeze(-1)  # (batch, seq_len-1, 1)
    token_log_probs = torch.gather(log_probs[:, :-1, :], dim=-1, index=target_ids).squeeze(-1)

    return token_log_probs


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean of ``values`` over positions where ``mask`` is True/1."""
    return (values * mask).sum() / mask.sum().clamp(min=1e-8)
