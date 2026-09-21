"""Combination of several forecasters into one forecast.

Averaging forecasts of structurally different models, for example a
LASSO model and a neural network, is one of the most reliable ways to
reduce electricity price forecast errors. Every member is fitted on the
same data and the forecasts are combined slot by slot.
"""

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tsre.data.samples import SampleSet
from tsre.errors import ConfigError
from tsre.models.base import ForecastContext, Forecaster

MEMBER_KEYS = {"name", "params", "residual_to"}
METHODS = ("mean", "median")

MemberBuilder = Callable[
    [str, ForecastContext, dict[str, Any] | None, str | None], Forecaster
]


class EnsembleForecaster(Forecaster):
    """Average the forecasts of several member forecasters."""

    name = "ensemble"

    def __init__(
        self,
        context: ForecastContext,
        members: list[dict[str, Any]] | None = None,
        method: str = "mean",
        weights: list[float] | None = None,
        builder: MemberBuilder | None = None,
    ) -> None:
        """Create the members.

        Args:
            context: Shared resources.
            members: Member definitions with ``name`` and optional
                ``params`` and ``residual_to`` keys.
            method: ``"mean"`` or ``"median"``.
            weights: Optional member weights of the mean.
            builder: Function that creates a forecaster by name,
                supplied by the registry.

        Raises:
            ConfigError: If the definition is invalid.
        """
        super().__init__(
            context, members=members, method=method, weights=weights
        )
        if not members or len(members) < 2:
            raise ConfigError("An ensemble needs at least two members.")
        if method not in METHODS:
            raise ConfigError(f"Ensemble method must be one of {METHODS}.")
        if weights is not None and (
            len(weights) != len(members) or min(weights) < 0
        ):
            raise ConfigError(
                "Ensemble weights must be non-negative, one per member."
            )
        if method == "median" and weights is not None:
            raise ConfigError("Weights are only supported by the mean.")
        if builder is None:
            raise ConfigError("Ensembles must be created by the registry.")
        self.method = method
        self.weights = None if weights is None else np.asarray(weights, float)
        self.members: list[Forecaster] = []
        for number, member in enumerate(members):
            unknown = sorted(set(member) - MEMBER_KEYS)
            if unknown or "name" not in member:
                raise ConfigError(
                    f"Ensemble member {number} needs a 'name' and may only "
                    f"define {sorted(MEMBER_KEYS)}."
                )
            self.members.append(
                builder(
                    str(member["name"]),
                    context,
                    member.get("params"),
                    member.get("residual_to"),
                )
            )
        self.uses_validation = any(
            member.uses_validation for member in self.members
        )

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Fit every member.

        Members that do not use validation data are fitted on training
        and validation samples together.

        Args:
            train: Training samples.
            valid: Optional validation samples.

        Returns:
            Fit summaries of the members.
        """
        summaries = {}
        combined = train
        if valid is not None and len(valid):
            combined = SampleSet.concatenate([train, valid])
        for number, member in enumerate(self.members):
            if member.uses_validation:
                summary = member.fit(train, valid)
            else:
                summary = member.fit(combined)
            summaries[f"member_{number}"] = summary
        return summaries

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Combine the member forecasts.

        Args:
            samples: Forecast samples.

        Returns:
            Combined forecasts in market units.
        """
        stacked = np.stack(
            [member.predict(samples) for member in self.members]
        )
        if self.method in ("median", "mean") and self.weights is None:
            reduce = np.nanmedian if self.method == "median" else np.nanmean
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                combined = reduce(stacked, axis=0)
        else:
            present = np.isfinite(stacked)
            weights = self.weights[:, None, None] * present
            total = weights.sum(axis=0)
            weighted = np.where(present, stacked, 0.0) * weights
            combined = np.where(
                total > 0,
                weighted.sum(axis=0) / np.maximum(total, 1e-12),
                np.nan,
            )
        return self.mask_window(combined, samples)

    def save_state(self, directory: Path) -> None:
        """Persist every member in its own subdirectory.

        Args:
            directory: Target directory.
        """
        for number, member in enumerate(self.members):
            member_directory = directory / f"member_{number}"
            member_directory.mkdir(parents=True, exist_ok=True)
            member.save_state(member_directory)

    def load_state(self, directory: Path) -> None:
        """Restore every member from its subdirectory.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        for number, member in enumerate(self.members):
            member.load_state(directory / f"member_{number}")
