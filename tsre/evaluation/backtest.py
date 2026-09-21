"""Walk-forward evaluation of forecasters."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tsre.data.samples import SampleSet
from tsre.data.splits import Fold
from tsre.models.base import Forecaster

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Forecasts collected over all folds.

    Attributes:
        samples: Evaluated samples in chronological order.
        forecasts: Forecasts per forecaster aligned with ``samples``.
        folds: Per fold and forecaster fit summaries and timings.
    """

    samples: SampleSet
    forecasts: dict[str, np.ndarray]
    folds: list[dict[str, Any]] = field(default_factory=list)


def clip_forecast(
    forecast: np.ndarray, bounds: tuple[float, float] | None
) -> np.ndarray:
    """Clip forecasts to market price limits.

    Args:
        forecast: Forecast values with ``NaN`` for empty slots.
        bounds: Lower and upper limit, no clipping if ``None``.

    Returns:
        The clipped forecast.
    """
    if bounds is None:
        return forecast
    return np.clip(forecast, bounds[0], bounds[1])


def run_walk_forward(
    samples: SampleSet,
    folds: list[Fold],
    factories: dict[str, Callable[[], Forecaster]],
    bounds: tuple[float, float] | None,
) -> BacktestResult:
    """Refit every forecaster on each fold and forecast its test days.

    Forecasters that use validation data are fitted on the fold's
    training samples and stopped early on its validation samples. The
    other forecasters are fitted on both.

    Args:
        samples: All samples.
        folds: Refit schedule.
        factories: Callables creating fresh forecasters by name.
        bounds: Market price limits used to clip forecasts.

    Returns:
        Forecasts of every forecaster over all test days.
    """
    test_mask = np.zeros(len(samples), dtype=bool)
    for fold in folds:
        test_mask |= fold.test
    positions = np.flatnonzero(test_mask)
    order = positions[np.argsort(samples.dates[positions], kind="stable")]
    evaluated = samples.subset(order)
    lookup = {int(position): row for row, position in enumerate(order)}
    forecasts = {
        name: np.full((len(order), samples.slots_per_day), np.nan)
        for name in factories
    }
    fold_reports = []
    for fold in folds:
        test_positions = np.flatnonzero(fold.test)
        rows = [lookup[int(position)] for position in test_positions]
        test = samples.subset(test_positions)
        logger.info(
            "Fold %d: forecasting %s..%s (%d days), %d training days",
            fold.index,
            fold.test_start,
            fold.test_end,
            len(test),
            int((fold.train | fold.valid).sum()),
        )
        report: dict[str, Any] = {
            "fold": fold.index,
            "test_start": str(fold.test_start),
            "test_end": str(fold.test_end),
            "test_days": len(test),
            "forecasters": {},
        }
        for name, factory in factories.items():
            forecaster = factory()
            started = time.perf_counter()
            if forecaster.uses_validation:
                summary = forecaster.fit(
                    samples.subset(fold.train), samples.subset(fold.valid)
                )
            else:
                summary = forecaster.fit(
                    samples.subset(fold.train | fold.valid)
                )
            forecast = clip_forecast(forecaster.predict(test), bounds)
            forecasts[name][rows] = forecast
            report["forecasters"][name] = {
                **summary,
                "seconds": round(time.perf_counter() - started, 2),
            }
        fold_reports.append(report)
    return BacktestResult(
        samples=evaluated, forecasts=forecasts, folds=fold_reports
    )
