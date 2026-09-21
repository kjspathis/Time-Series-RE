"""Naive benchmarks used to judge whether a model adds value."""

from typing import Any

import numpy as np

from tsre.data.samples import SampleSet
from tsre.errors import ModelError
from tsre.models.base import ForecastContext, Forecaster


class NaiveDayForecaster(Forecaster):
    """Repeat the target of an earlier delivery day.

    Missing slots fall back to the same slot one week earlier and then
    to the most recent observed day.
    """

    name = "naive_day"

    def __init__(self, context: ForecastContext, days_back: int = 1) -> None:
        """Create the benchmark.

        Args:
            context: Shared resources.
            days_back: Delivery day offset that is repeated.
        """
        super().__init__(context, days_back=days_back)
        self.days_back = days_back

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Naive benchmarks need no fitting.

        Args:
            train: Ignored.
            valid: Ignored.

        Returns:
            Empty summary.
        """
        return {}

    def _history(self, samples: SampleSet, days_back: int) -> np.ndarray:
        """Target values of an earlier day, ``NaN`` outside the window.

        Args:
            samples: Forecast samples.
            days_back: Delivery day offset.

        Returns:
            Array of shape ``(samples, slots_per_day)``.
        """
        if days_back > samples.lookback_days:
            return np.full((len(samples), samples.slots_per_day), np.nan)
        return samples.past_day(days_back, samples.target_name).astype(float)

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast with the configured day offset and fallbacks.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the lookback is shorter than ``days_back``.
        """
        if self.days_back > samples.lookback_days:
            raise ModelError(
                f"{self.name} needs a lookback of at least "
                f"{self.days_back} days."
            )
        forecast = self._history(samples, self.days_back)
        return self.mask_window(self._fill(forecast, samples), samples)

    def _fill(self, forecast: np.ndarray, samples: SampleSet) -> np.ndarray:
        """Fill missing slots from older days.

        Args:
            forecast: Forecast with possible ``NaN`` entries.
            samples: Forecast samples.

        Returns:
            Forecast with as many gaps filled as possible.
        """
        result = forecast.copy()
        for days_back in [7, *range(1, samples.lookback_days + 1)]:
            gaps = np.isnan(result)
            if not gaps.any():
                break
            result[gaps] = self._history(samples, days_back)[gaps]
        return result


class SimilarDayForecaster(NaiveDayForecaster):
    """Repeat last week for Monday and weekends, else yesterday.

    This is the naive benchmark of Lago et al. (2021), "Forecasting
    day-ahead electricity prices: A review of state-of-the-art
    algorithms, best practices and an open-access benchmark".
    """

    name = "naive_similar_day"

    def __init__(self, context: ForecastContext) -> None:
        """Create the benchmark.

        Args:
            context: Shared resources.
        """
        super().__init__(context, days_back=7)

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast by weekday dependent repetition.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the lookback is shorter than seven days.
        """
        if samples.lookback_days < 7:
            raise ModelError(f"{self.name} needs a lookback of 7 days.")
        weekly = np.isin(samples.weekdays, [0, 5, 6])
        forecast = np.where(
            weekly[:, None],
            self._history(samples, 7),
            self._history(samples, 1),
        )
        return self.mask_window(self._fill(forecast, samples), samples)


class NaiveSeriesForecaster(Forecaster):
    """Use another series published for the delivery day as forecast.

    For intraday auctions the day-ahead price of the same delivery day
    is known at issuance time and is a strong benchmark.
    """

    name = "naive_series"

    def __init__(self, context: ForecastContext, series: str = "DAM") -> None:
        """Create the benchmark.

        Args:
            context: Shared resources.
            series: Series whose same-day values are repeated.
        """
        super().__init__(context, series=series)
        self.series = series

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Naive benchmarks need no fitting.

        Args:
            train: Ignored.
            valid: Ignored.

        Returns:
            Empty summary.
        """
        return {}

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast with the same-day values of the configured series.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the series is not known for the delivery day.
        """
        if self.series not in samples.future_names:
            raise ModelError(
                f"Series '{self.series}' is not published before the "
                f"issuance of {samples.target_name}."
            )
        column = samples.future_names.index(self.series)
        forecast = samples.future[:, :, column].astype(float)
        return self.mask_window(forecast, samples)
