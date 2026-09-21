"""Network interface shared by every neural architecture."""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from tsre.data.samples import SampleSet
from tsre.errors import ConfigError
from tsre.training.losses import masked_loss


@dataclass(frozen=True)
class NetworkSpec:
    """Input and output dimensions of a network.

    Attributes:
        lookback_days: Days in the past block.
        slots_per_day: Slots per delivery day.
        past_features: Columns of the past block.
        future_features: Columns of the future block.
        target_past_index: Column of the target in the past block.
        future_in_past: Past block column of every future column.
    """

    lookback_days: int
    slots_per_day: int
    past_features: int
    future_features: int
    target_past_index: int
    future_in_past: tuple[int, ...]

    @property
    def past_steps(self) -> int:
        """Time steps in the past block."""
        return self.lookback_days * self.slots_per_day

    @classmethod
    def from_samples(cls, samples: SampleSet) -> "NetworkSpec":
        """Derive the dimensions of a sample set.

        Args:
            samples: Samples the network will process.

        Returns:
            The network specification.
        """
        return cls(
            lookback_days=samples.lookback_days,
            slots_per_day=samples.slots_per_day,
            past_features=len(samples.past_names),
            future_features=len(samples.future_names),
            target_past_index=samples.target_past_index,
            future_in_past=tuple(
                samples.past_names.index(name) for name in samples.future_names
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise the specification.

        Returns:
            JSON compatible dictionary.
        """
        values = asdict(self)
        values["future_in_past"] = list(self.future_in_past)
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "NetworkSpec":
        """Restore a specification from :meth:`to_dict` output.

        Args:
            values: Serialised specification.

        Returns:
            The specification.
        """
        values = dict(values)
        values["future_in_past"] = tuple(values["future_in_past"])
        return cls(**values)


class ForecastNetwork(nn.Module):
    """Base class of networks trained by :class:`tsre.training.Trainer`.

    Batches are dictionaries with the tensors ``past`` and
    ``past_mask`` of shape ``(batch, past_steps, past_features)``,
    ``future`` and ``future_mask`` of shape ``(batch, slots,
    future_features)`` and ``target`` and ``target_mask`` of shape
    ``(batch, slots)``. Missing values are zero and flagged by masks.
    """

    def __init__(
        self,
        spec: NetworkSpec,
        loss_name: str = "mae",
        huber_delta: float = 1.0,
    ) -> None:
        """Store the specification and loss settings.

        Args:
            spec: Input and output dimensions.
            loss_name: Point forecast loss.
            huber_delta: Threshold of the Huber loss.
        """
        super().__init__()
        self.spec = spec
        self.loss_name = loss_name
        self.huber_delta = huber_delta

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute point forecasts in scaled target units.

        Args:
            batch: Batch tensors.

        Returns:
            Tensor of shape ``(batch, slots)``.
        """
        raise NotImplementedError

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the training loss of a batch.

        Args:
            batch: Batch tensors.

        Returns:
            Scalar loss over observed target slots.
        """
        return masked_loss(
            self.loss_name,
            self(batch),
            batch["target"],
            batch["target_mask"],
            self.huber_delta,
        )

    def predict(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute point forecasts for inference.

        Args:
            batch: Batch tensors.

        Returns:
            Tensor of shape ``(batch, slots)``.
        """
        return self(batch)


def pop_params(
    params: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    """Merge user parameters into defaults and reject unknown keys.

    Args:
        params: Parameters from the configuration.
        defaults: Allowed parameters with their default values.

    Returns:
        The merged parameters.

    Raises:
        ConfigError: If unknown parameters are present.
    """
    unknown = sorted(set(params) - set(defaults))
    if unknown:
        raise ConfigError(
            f"Unknown model parameter(s) {unknown}. "
            f"Allowed: {sorted(defaults)}."
        )
    return {**defaults, **params}
