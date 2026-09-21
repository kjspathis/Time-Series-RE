"""Losses that ignore missing target slots."""

import torch
import torch.nn.functional as functional

from tsre.errors import ConfigError

SMAPE_EPSILON = 1e-6


def masked_loss(
    name: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Average a pointwise loss over observed target slots.

    Args:
        name: ``"mse"``, ``"mae"``, ``"huber"`` or ``"smape"``.
        prediction: Forecast tensor.
        target: Target tensor of the same shape.
        mask: Tensor with ones for observed slots.
        huber_delta: Threshold of the Huber loss.

    Returns:
        Scalar loss.

    Raises:
        ConfigError: If the loss name is unknown.
    """
    if name == "mse":
        errors = (prediction - target) ** 2
    elif name == "mae":
        errors = (prediction - target).abs()
    elif name == "huber":
        errors = functional.huber_loss(
            prediction, target, reduction="none", delta=huber_delta
        )
    elif name == "smape":
        errors = (
            2.0
            * (prediction - target).abs()
            / (prediction.abs() + target.abs() + SMAPE_EPSILON)
        )
    else:
        raise ConfigError(f"Unknown loss '{name}'.")
    weights = mask.to(errors.dtype)
    return (errors * weights).sum() / weights.sum().clamp_min(1.0)
