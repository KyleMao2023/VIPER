"""Explicit feature interfaces for Hugging Face Vision Transformer encoders.

Supports both token interfaces analyzed in the VIPER paper:
- ``encoder_pre_final_ln``: output of the last transformer encoder block before
  the final LayerNorm (``outputs.hidden_states[-1]``).
- ``last_hidden_state_post_final_ln``: post-final-LayerNorm sequence returned
  as ``outputs.last_hidden_state``.
"""

from typing import Any, Tuple, Union

import torch
from torch import nn

FEATURE_INTERFACES: Tuple[str, str] = (
    "encoder_pre_final_ln",
    "last_hidden_state_post_final_ln",
)


def extract_tokens_from_outputs(outputs: Any, interface: str = "encoder_pre_final_ln") -> torch.Tensor:
    """Select the requested token sequence from a Hugging Face ViT output object."""
    if interface not in FEATURE_INTERFACES:
        raise ValueError(
            f"Unknown feature interface {interface!r}; choose from {FEATURE_INTERFACES}."
        )
    if interface == "encoder_pre_final_ln":
        if getattr(outputs, "hidden_states", None) is None:
            raise ValueError(
                "Interface 'encoder_pre_final_ln' requires output_hidden_states=True."
            )
        return outputs.hidden_states[-1]
    last_hidden = getattr(outputs, "last_hidden_state", None)
    if last_hidden is None:
        raise ValueError(
            "Interface 'last_hidden_state_post_final_ln' requires a ViTModel output "
            "containing 'last_hidden_state'."
        )
    return last_hidden


def extract_vit_tokens(
    model: nn.Module,
    pixel_values: torch.Tensor,
    interface: str = "encoder_pre_final_ln",
    return_logits: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run a Hugging Face ViT backbone and return tokens at the chosen interface.

    Works seamlessly with both ``ViTForImageClassification`` and ``ViTModel``.
    """
    if interface not in FEATURE_INTERFACES:
        raise ValueError(
            f"Unknown feature interface {interface!r}; choose from {FEATURE_INTERFACES}."
        )
    need_hidden = interface == "encoder_pre_final_ln"

    if hasattr(model, "vit") and hasattr(model, "classifier"):
        vit_outputs = model.vit(
            pixel_values=pixel_values,
            output_hidden_states=need_hidden,
            return_dict=True,
        )
        tokens = extract_tokens_from_outputs(vit_outputs, interface=interface)
        if return_logits:
            logits = model.classifier(vit_outputs.last_hidden_state[:, 0, :])
            return tokens, logits
        return tokens

    outputs = model(
        pixel_values=pixel_values,
        output_hidden_states=need_hidden,
        return_dict=True,
    )
    tokens = extract_tokens_from_outputs(outputs, interface=interface)
    if return_logits:
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise ValueError("Model does not expose classification logits.")
        return tokens, logits
    return tokens
