"""Per-series scaling fitted on training samples only."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from tsre.data.calendar import CALENDAR_PREFIX
from tsre.data.samples import SampleSet
from tsre.errors import DataError

EPSILON = 1e-6
MAD_TO_STD = 1.4826


@dataclass
class SeriesScaler:
    """Affine or inverse hyperbolic sine scaling of one series.

    ``standard``, ``minmax`` and ``robust`` apply ``(x - center) /
    scale``. ``asinh`` applies ``asinh((x - center) / scale)`` with the
    median and the scaled median absolute deviation, which dampens
    price spikes while keeping negative prices well defined.

    Attributes:
        method: Scaling method.
        center: Location parameter.
        scale: Dispersion parameter.
    """

    method: str = "none"
    center: float = 0.0
    scale: float = 1.0

    @classmethod
    def fit(cls, method: str, values: np.ndarray) -> "SeriesScaler":
        """Estimate scaling parameters from observed values.

        Args:
            method: One of ``none``, ``standard``, ``minmax``,
                ``robust`` or ``asinh``.
            values: Values of any shape, ``NaN`` entries are ignored.

        Returns:
            The fitted scaler.

        Raises:
            DataError: If the method is unknown.
        """
        finite = values[np.isfinite(values)].astype(float)
        if method == "none" or finite.size == 0:
            return cls("none" if finite.size == 0 else method)
        if method == "standard":
            center, scale = finite.mean(), finite.std()
        elif method == "minmax":
            center, scale = finite.min(), finite.max() - finite.min()
        elif method == "robust":
            q25, median, q75 = np.percentile(finite, [25, 50, 75])
            center, scale = median, q75 - q25
            if scale < EPSILON:
                scale = finite.std()
        elif method == "asinh":
            center = float(np.median(finite))
            scale = MAD_TO_STD * float(np.median(np.abs(finite - center)))
            if scale < EPSILON:
                scale = finite.std()
        else:
            raise DataError(f"Unknown scaling method '{method}'.")
        return cls(
            method, float(center), float(scale if scale > EPSILON else 1.0)
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Scale values.

        Args:
            values: Values in original units.

        Returns:
            Scaled values with ``NaN`` preserved.
        """
        if self.method == "none":
            return values
        scaled = (values - self.center) / self.scale
        return np.arcsinh(scaled) if self.method == "asinh" else scaled

    def inverse(self, values: np.ndarray) -> np.ndarray:
        """Map scaled values back to original units.

        Args:
            values: Scaled values.

        Returns:
            Values in original units.
        """
        if self.method == "none":
            return values
        if self.method == "asinh":
            values = np.sinh(values)
        return values * self.scale + self.center

    def to_dict(self) -> dict[str, Any]:
        """Serialise the parameters.

        Returns:
            JSON compatible dictionary.
        """
        return {
            "method": self.method,
            "center": self.center,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SeriesScaler":
        """Restore a scaler from :meth:`to_dict` output.

        Args:
            values: Serialised parameters.

        Returns:
            The scaler.
        """
        return cls(
            str(values["method"]),
            float(values["center"]),
            float(values["scale"]),
        )


@dataclass
class SampleScaler:
    """Scalers of every input column and of the target.

    Attributes:
        features: Scaler of each series or calendar column by name.
        target: Scaler of the target.
    """

    features: dict[str, SeriesScaler]
    target: SeriesScaler

    @classmethod
    def fit(
        cls, samples: SampleSet, feature_method: str, target_method: str
    ) -> "SampleScaler":
        """Fit scalers on training samples.

        Calendar columns are never scaled. A series that appears in
        both blocks uses the parameters estimated on the past block.

        Args:
            samples: Training samples.
            feature_method: Method for input series.
            target_method: Method for the target.

        Returns:
            The fitted scalers.
        """
        features = {}
        for column, name in enumerate(samples.past_names):
            method = (
                "none" if name.startswith(CALENDAR_PREFIX) else feature_method
            )
            features[name] = SeriesScaler.fit(
                method, samples.past[:, :, column]
            )
        for column, name in enumerate(samples.future_names):
            if name not in features:
                method = (
                    "none"
                    if name.startswith(CALENDAR_PREFIX)
                    else feature_method
                )
                features[name] = SeriesScaler.fit(
                    method, samples.future[:, :, column]
                )
        target = SeriesScaler.fit(target_method, samples.target)
        return cls(features=features, target=target)

    def transform_block(
        self, block: np.ndarray, names: list[str]
    ) -> np.ndarray:
        """Scale a past or future block column by column.

        Args:
            block: Array with columns on the last axis.
            names: Column names.

        Returns:
            Scaled copy of the block with ``NaN`` preserved.
        """
        scaled = np.empty_like(block)
        for column, name in enumerate(names):
            scaled[..., column] = self.features[name].transform(
                block[..., column]
            )
        return scaled

    def to_dict(self) -> dict[str, Any]:
        """Serialise the scalers.

        Returns:
            JSON compatible dictionary.
        """
        return {
            "features": {
                name: scaler.to_dict()
                for name, scaler in self.features.items()
            },
            "target": self.target.to_dict(),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SampleScaler":
        """Restore scalers from :meth:`to_dict` output.

        Args:
            values: Serialised scalers.

        Returns:
            The scalers.
        """
        return cls(
            features={
                name: SeriesScaler.from_dict(item)
                for name, item in values["features"].items()
            },
            target=SeriesScaler.from_dict(values["target"]),
        )
