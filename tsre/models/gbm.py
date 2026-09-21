"""Gradient boosted trees on per-slot features.

A single histogram gradient boosting model is trained on one row per
delivery day and slot. Each row holds the slot and weekday, calendar
features, same-slot values of every input series on selected earlier
days, daily summary statistics of the previous day and, for series
published before issuance, the same-slot value and daily mean of the
delivery day itself. Missing and unpublished values are passed as
``NaN`` and handled natively by the trees.
"""

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from tsre.data.calendar import CALENDAR_PREFIX
from tsre.data.samples import SampleSet
from tsre.data.scaling import SeriesScaler
from tsre.errors import ModelError
from tsre.models.base import ForecastContext, Forecaster


def _nan_stat(statistic: Any, values: np.ndarray) -> np.ndarray:
    """Apply a NaN-aware daily statistic without warnings.

    Args:
        statistic: NumPy NaN-aware reduction such as ``np.nanmean``.
        values: Array of shape ``(samples, slots)``.

    Returns:
        One value per sample, ``NaN`` for fully missing days.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return statistic(values, axis=1)


class GradientBoostingForecaster(Forecaster):
    """Global histogram gradient boosting model over delivery slots."""

    name = "gbm"

    def __init__(
        self,
        context: ForecastContext,
        lag_days: list[int] | None = None,
        loss: str = "absolute_error",
        learning_rate: float = 0.05,
        max_iter: int = 400,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        target_transform: str = "asinh",
    ) -> None:
        """Create the forecaster.

        Args:
            context: Shared resources.
            lag_days: Earlier days whose same-slot values are features.
            loss: Loss of the boosting model.
            learning_rate: Shrinkage of each tree.
            max_iter: Number of boosting iterations.
            max_leaf_nodes: Leaves per tree.
            min_samples_leaf: Minimum rows per leaf.
            l2_regularization: L2 penalty on leaf values.
            target_transform: Scaling applied to the target.
        """
        lag_days = lag_days or [1, 2, 7]
        super().__init__(
            context,
            lag_days=lag_days,
            loss=loss,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            target_transform=target_transform,
        )
        self.lag_days = [int(day) for day in lag_days]
        self.target_transform = target_transform
        self.target_scaler = SeriesScaler()
        self.model: HistGradientBoostingRegressor | None = None
        self.keep_columns = np.zeros(0, dtype=bool)

    def _rows(self, samples: SampleSet) -> tuple[np.ndarray, np.ndarray]:
        """Build the per-slot feature matrix.

        Args:
            samples: Samples to encode.

        Returns:
            Feature matrix and the positions ``(sample, slot)`` of each
            row.
        """
        slots = np.flatnonzero(samples.target_window)
        n = len(samples)
        sample_index = np.repeat(np.arange(n), len(slots))
        slot_index = np.tile(slots, n)
        columns = [
            slot_index.astype(float),
            samples.weekdays[sample_index].astype(float),
        ]
        for column, name in enumerate(samples.future_names):
            values = samples.future[:, :, column]
            columns.append(values[sample_index, slot_index])
            if not name.startswith(CALENDAR_PREFIX):
                columns.append(_nan_stat(np.nanmean, values)[sample_index])
        series = [
            name
            for name in samples.past_names
            if not name.startswith(CALENDAR_PREFIX)
        ]
        for name in series:
            for days_back in self.lag_days:
                if days_back > samples.lookback_days:
                    continue
                profile = samples.past_day(days_back, name)
                columns.append(profile[sample_index, slot_index])
            previous = samples.past_day(1, name)
            for statistic in (np.nanmean, np.nanmin, np.nanmax):
                columns.append(_nan_stat(statistic, previous)[sample_index])
        matrix = np.column_stack(columns).astype(float)
        positions = np.column_stack([sample_index, slot_index])
        return matrix, positions

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Fit the boosting model.

        Args:
            train: Training samples.
            valid: Ignored.

        Returns:
            Summary with the number of rows and features.

        Raises:
            ModelError: If no training row has a target.
        """
        self.target_scaler = SeriesScaler.fit(
            self.target_transform, train.target
        )
        matrix, positions = self._rows(train)
        target = train.target[positions[:, 0], positions[:, 1]].astype(float)
        usable = np.isfinite(target)
        if not usable.any():
            raise ModelError("No training rows with a target value.")
        self.keep_columns = np.isfinite(matrix[usable]).any(axis=0)
        matrix = matrix[:, self.keep_columns]
        self.model = HistGradientBoostingRegressor(
            loss=self.params["loss"],
            learning_rate=self.params["learning_rate"],
            max_iter=self.params["max_iter"],
            max_leaf_nodes=self.params["max_leaf_nodes"],
            min_samples_leaf=self.params["min_samples_leaf"],
            l2_regularization=self.params["l2_regularization"],
            categorical_features=[0, 1],
            early_stopping=False,
            random_state=self.context.config.experiment.seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            self.model.fit(
                matrix[usable], self.target_scaler.transform(target[usable])
            )
        return {"rows": int(usable.sum()), "features": int(matrix.shape[1])}

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast every delivery slot.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the forecaster is not fitted.
        """
        if self.model is None:
            raise ModelError("The gradient boosting model is not fitted.")
        forecast = np.full((len(samples), samples.slots_per_day), np.nan)
        if len(samples) == 0:
            return forecast
        matrix, positions = self._rows(samples)
        scaled = self.model.predict(matrix[:, self.keep_columns])
        forecast[positions[:, 0], positions[:, 1]] = (
            self.target_scaler.inverse(scaled)
        )
        return self.mask_window(forecast, samples)

    def save_state(self, directory: Path) -> None:
        """Store the fitted model and target scaler.

        Args:
            directory: Target directory.
        """
        joblib.dump(self.model, directory / "gbm.joblib")
        state = {
            "target_scaler": self.target_scaler.to_dict(),
            "keep_columns": self.keep_columns.tolist(),
        }
        (directory / "gbm_state.json").write_text(
            json.dumps(state), encoding="utf-8"
        )

    def load_state(self, directory: Path) -> None:
        """Restore the fitted model and target scaler.

        Only load artifacts produced by trusted runs, because joblib
        files can execute code when loaded.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        self.model = joblib.load(directory / "gbm.joblib")
        state = json.loads(
            (directory / "gbm_state.json").read_text(encoding="utf-8")
        )
        self.target_scaler = SeriesScaler.from_dict(state["target_scaler"])
        self.keep_columns = np.asarray(state["keep_columns"], dtype=bool)
