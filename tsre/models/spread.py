"""Forecast a target as a spread to a series known for the same day.

Intraday auction prices stay close to the most recent auction of the
same delivery day, which is published before their issuance. Modelling
the spread ``target - reference`` removes the shared price level and
lets any forecaster concentrate on the intraday premium.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from tsre.data.samples import SampleSet
from tsre.errors import ConfigError
from tsre.models.base import ForecastContext, Forecaster


class SpreadForecaster(Forecaster):
    """Wrap a forecaster so that it predicts a same-day spread."""

    name = "spread"

    def __init__(
        self, context: ForecastContext, inner: Forecaster, reference: str
    ) -> None:
        """Create the wrapper.

        Args:
            context: Shared resources.
            inner: Forecaster trained on the spread.
            reference: Series published for the delivery day before the
                target's issuance.
        """
        super().__init__(context, reference=reference)
        self.inner = inner
        self.reference = reference
        self.uses_validation = inner.uses_validation

    def _reference(self, samples: SampleSet) -> np.ndarray:
        """Values of the reference series on the delivery day.

        Args:
            samples: Samples that contain the reference in their future
                block.

        Returns:
            Array of shape ``(samples, slots_per_day)``.

        Raises:
            ConfigError: If the reference is not known for the day.
        """
        if self.reference not in samples.future_names:
            raise ConfigError(
                f"'model.residual_to: {self.reference}' is not published "
                f"before the issuance of {samples.target_name}."
            )
        column = samples.future_names.index(self.reference)
        return samples.future[:, :, column].astype(float)

    def _to_spread(self, samples: SampleSet) -> SampleSet:
        """Express target and history as spreads to the reference.

        The history of the reference series stays in the past block, so
        the price level remains available to the inner forecaster.

        Args:
            samples: Samples in market units.

        Returns:
            Samples whose target and target history are spreads.
        """
        spread = samples.target - self._reference(samples)
        past = samples.past.copy()
        target_column = samples.target_past_index
        reference_column = samples.past_names.index(self.reference)
        past[:, :, target_column] -= samples.past[:, :, reference_column]
        return replace(samples, past=past, target=spread.astype(np.float32))

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Fit the inner forecaster on spreads.

        Args:
            train: Training samples.
            valid: Optional validation samples.

        Returns:
            Fit summary of the inner forecaster.
        """
        spread_valid = None if valid is None else self._to_spread(valid)
        summary = self.inner.fit(self._to_spread(train), spread_valid)
        return {**summary, "residual_to": self.reference}

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast the spread and add the reference back.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.
        """
        spread = self.inner.predict(self._to_spread(samples))
        return self.mask_window(spread + self._reference(samples), samples)

    def save_state(self, directory: Path) -> None:
        """Persist the inner forecaster.

        Args:
            directory: Target directory.
        """
        self.inner.save_state(directory)

    def load_state(self, directory: Path) -> None:
        """Restore the inner forecaster.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        self.inner.load_state(directory)
