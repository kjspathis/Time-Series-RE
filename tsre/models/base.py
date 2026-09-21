"""Common interface of all forecasters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from tsre.config import Config
from tsre.data.samples import SampleSet
from tsre.errors import ModelError
from tsre.markets import MarketCatalog

if TYPE_CHECKING:
    from tsre.training.tracking import Tracker


@dataclass
class ForecastContext:
    """Shared resources handed to every forecaster.

    Attributes:
        config: Experiment configuration.
        catalog: Market catalog of the data.
        device: Device used by PyTorch models.
        tracker: Optional experiment tracker.
    """

    config: Config
    catalog: MarketCatalog
    device: torch.device
    tracker: "Tracker | None" = None


class Forecaster(ABC):
    """Base class of every forecaster.

    Forecasters receive samples in market units and return forecasts in
    market units. Values outside the target delivery window are
    returned as ``NaN``.

    Attributes:
        name: Registry name of the forecaster.
        uses_validation: Whether ``fit`` uses a separate validation set.
            Forecasters that do not use it receive training and
            validation samples together.
    """

    name: ClassVar[str] = "forecaster"
    uses_validation: ClassVar[bool] = False

    def __init__(self, context: ForecastContext, **params: Any) -> None:
        """Store the context and the forecaster parameters.

        Args:
            context: Shared resources.
            **params: Forecaster specific parameters.
        """
        self.context = context
        self.params = dict(params)

    @abstractmethod
    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Fit the forecaster.

        Args:
            train: Training samples.
            valid: Optional validation samples.

        Returns:
            Summary of the fit, for example the best epoch.
        """

    @abstractmethod
    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast the target of every sample.

        Args:
            samples: Samples to forecast.

        Returns:
            Array of shape ``(samples, slots_per_day)``.
        """

    def save_state(self, directory: Path) -> None:
        """Persist fitted state into a directory.

        Args:
            directory: Existing directory owned by this forecaster.
        """
        return None

    def load_state(self, directory: Path) -> None:
        """Restore fitted state from a directory.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        return None

    @staticmethod
    def mask_window(forecast: np.ndarray, samples: SampleSet) -> np.ndarray:
        """Blank forecasts outside the target delivery window.

        Args:
            forecast: Forecast of shape ``(samples, slots_per_day)``.
            samples: Forecast samples.

        Returns:
            The forecast with ``NaN`` outside the delivery window.

        Raises:
            ModelError: If the forecast has the wrong shape.
        """
        expected = (len(samples), samples.slots_per_day)
        if forecast.shape != expected:
            raise ModelError(
                f"Forecast shape {forecast.shape} differs from {expected}."
            )
        result = forecast.astype(float, copy=True)
        result[:, ~samples.target_window] = np.nan
        return result
