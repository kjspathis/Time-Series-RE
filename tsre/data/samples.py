"""Delivery day samples that respect information availability.

A sample describes the forecast of one target market for one delivery
day ``D`` and contains:

* ``past``: every input series over the ``lookback_days`` days before
  ``D`` with shape ``(lookback_days * slots, past_features)``,
* ``future``: the inputs already published for day ``D`` itself at the
  issuance time of the target, with shape ``(slots, future_features)``,
* ``target``: the target series on day ``D`` with shape ``(slots,)``.

Values that are missing, outside a series' delivery window or not yet
published at issuance time are stored as ``NaN``. Unpublished values
are therefore physically absent from the arrays and cannot leak into
any model, whatever the model does with the data.
"""

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from tsre.config import MissingDataConfig
from tsre.data.calendar import calendar_feature_names, calendar_features
from tsre.errors import ConfigError, DataAvailabilityError, DataError
from tsre.markets import MarketCatalog
from tsre.timegrid import DailyGrid

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeaturePlan:
    """Input layout of a forecasting task.

    Attributes:
        target: Target series name.
        series: Input series names with the target first.
        lags: Availability lag of each input series, clipped at zero.
        windows: Delivery window mask of each input series.
        calendar: Calendar feature groups.
        holiday_calendar: Calendar used by the holiday feature.
        resolution_minutes: Slot length.
        lookback_days: Days of history in each sample.
    """

    target: str
    series: list[str]
    lags: dict[str, int]
    windows: dict[str, np.ndarray]
    calendar: list[str]
    holiday_calendar: str | None
    resolution_minutes: int
    lookback_days: int

    @property
    def slots_per_day(self) -> int:
        """Slots per delivery day."""
        return 1440 // self.resolution_minutes

    @property
    def future_series(self) -> list[str]:
        """Input series whose values for day ``D`` are known."""
        return [name for name in self.series if self.lags[name] == 0]

    @property
    def calendar_names(self) -> list[str]:
        """Expanded calendar feature column names."""
        return calendar_feature_names(self.calendar)

    @property
    def past_names(self) -> list[str]:
        """Column names of the past block."""
        return [*self.series, *self.calendar_names]

    @property
    def future_names(self) -> list[str]:
        """Column names of the future block."""
        return [*self.future_series, *self.calendar_names]

    def describe(self) -> dict[str, Any]:
        """Summarise the plan for logs and run metadata.

        Returns:
            Plain dictionary describing the plan.
        """
        return {
            "target": self.target,
            "series": list(self.series),
            "availability_lag_days": dict(self.lags),
            "future_known_series": self.future_series,
            "calendar": list(self.calendar),
            "resolution_minutes": self.resolution_minutes,
            "lookback_days": self.lookback_days,
        }


def make_feature_plan(
    catalog: MarketCatalog,
    target: str,
    inputs: Sequence[str],
    calendar: Sequence[str],
    holiday_calendar: str | None,
    resolution_minutes: int,
    lookback_days: int,
) -> FeaturePlan:
    """Derive the input layout of a target from the market catalog.

    Args:
        catalog: Market catalog.
        target: Target series name.
        inputs: Input series names. The target is added if missing.
        calendar: Calendar feature groups.
        holiday_calendar: Calendar used by the holiday feature.
        resolution_minutes: Slot length.
        lookback_days: Days of history in each sample.

    Returns:
        The feature plan.

    Raises:
        ConfigError: If a series is unknown or can never be observed
            inside the lookback window.
    """
    catalog.target(target)
    series = [target, *[name for name in inputs if name != target]]
    if len(set(series)) != len(series):
        raise ConfigError(f"Duplicate input series in {list(inputs)}.")
    lags = {name: max(catalog.lag(target, name), 0) for name in series}
    unusable = [name for name, lag in lags.items() if lag > lookback_days]
    if unusable:
        raise ConfigError(
            f"Series {unusable} are published too late for a lookback of "
            f"{lookback_days} days; increase 'data.lookback_days'."
        )
    windows = {
        name: catalog.get(name).delivery_mask(resolution_minutes)
        for name in series
    }
    return FeaturePlan(
        target=target,
        series=series,
        lags=lags,
        windows=windows,
        calendar=list(calendar),
        holiday_calendar=holiday_calendar,
        resolution_minutes=resolution_minutes,
        lookback_days=lookback_days,
    )


@dataclass
class SampleSet:
    """A batch of delivery day samples.

    Attributes:
        dates: Delivery days as ``datetime64[D]``.
        past: Past block, see the module documentation.
        future: Future block, see the module documentation.
        target: Target values in market units.
        past_names: Column names of the past block.
        future_names: Column names of the future block.
        target_name: Target series name.
        resolution_minutes: Slot length.
        lookback_days: Days of history in each sample.
        target_window: Delivery window mask of the target.
        groups: Integer identifier of the source series of each sample.
    """

    dates: np.ndarray
    past: np.ndarray
    future: np.ndarray
    target: np.ndarray
    past_names: list[str]
    future_names: list[str]
    target_name: str
    resolution_minutes: int
    lookback_days: int
    target_window: np.ndarray
    groups: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def __post_init__(self) -> None:
        """Validate shapes and fill default group identifiers.

        Raises:
            DataError: If array shapes are inconsistent.
        """
        n = len(self.dates)
        slots = self.slots_per_day
        expected = {
            "past": (n, self.lookback_days * slots, len(self.past_names)),
            "future": (n, slots, len(self.future_names)),
            "target": (n, slots),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise DataError(
                    f"SampleSet.{name} has shape {getattr(self, name).shape}, "
                    f"expected {shape}."
                )
        if self.groups.shape != (n,):
            if self.groups.size:
                raise DataError("SampleSet.groups has the wrong length.")
            self.groups = np.zeros(n, dtype=int)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.dates)

    @property
    def slots_per_day(self) -> int:
        """Slots per delivery day."""
        return 1440 // self.resolution_minutes

    @property
    def target_past_index(self) -> int:
        """Column of the target series in the past block."""
        return self.past_names.index(self.target_name)

    @property
    def weekdays(self) -> np.ndarray:
        """Day of week of every sample, Monday being zero."""
        return pd.DatetimeIndex(self.dates).dayofweek.to_numpy()

    def subset(self, selection: np.ndarray) -> "SampleSet":
        """Select samples by boolean mask or integer positions.

        Args:
            selection: Boolean mask or integer indices.

        Returns:
            A new sample set.
        """
        return replace(
            self,
            dates=self.dates[selection],
            past=self.past[selection],
            future=self.future[selection],
            target=self.target[selection],
            groups=self.groups[selection],
        )

    def past_day(self, days_back: int, name: str) -> np.ndarray:
        """Values of a past series on day ``D - days_back``.

        Args:
            days_back: Days before the delivery day, from 1 to
                ``lookback_days``.
            name: Past block column name.

        Returns:
            Array of shape ``(samples, slots_per_day)``.

        Raises:
            DataError: If ``days_back`` is outside the lookback window.
        """
        if not 1 <= days_back <= self.lookback_days:
            raise DataError(
                f"Day D-{days_back} is outside the lookback window of "
                f"{self.lookback_days} days."
            )
        slots = self.slots_per_day
        begin = (self.lookback_days - days_back) * slots
        column = self.past_names.index(name)
        return self.past[:, begin : begin + slots, column]

    @staticmethod
    def concatenate(parts: Sequence["SampleSet"]) -> "SampleSet":
        """Join sample sets with identical layouts.

        Args:
            parts: Sample sets to join.

        Returns:
            The joined sample set.

        Raises:
            DataError: If no parts are given or layouts differ.
        """
        if not parts:
            raise DataError("Cannot concatenate an empty list of samples.")
        first = parts[0]
        for part in parts[1:]:
            if (
                part.past_names != first.past_names
                or part.future_names != first.future_names
                or part.lookback_days != first.lookback_days
                or part.resolution_minutes != first.resolution_minutes
            ):
                raise DataError("Sample sets have different layouts.")
        return replace(
            first,
            dates=np.concatenate([part.dates for part in parts]),
            past=np.concatenate([part.past for part in parts]),
            future=np.concatenate([part.future for part in parts]),
            target=np.concatenate([part.target for part in parts]),
            groups=np.concatenate([part.groups for part in parts]),
        )


@dataclass
class BuildReport:
    """Statistics about the delivery days considered as samples.

    Attributes:
        candidates: Days with a complete lookback window in the grid.
        kept: Days that became samples.
        dropped: Count of dropped days per reason.
    """

    candidates: int = 0
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)


def build_samples(
    grid: DailyGrid,
    plan: FeaturePlan,
    missing: MissingDataConfig,
    days: Sequence[dt.date] | None = None,
    require_target: bool = True,
    strict: bool = False,
    group: int = 0,
) -> tuple[SampleSet, BuildReport]:
    """Build samples for the delivery days of a grid.

    Args:
        grid: Grid holding every series of the plan.
        plan: Feature plan of the forecasting task.
        missing: Missing data thresholds.
        days: Delivery days to consider, every day with a complete
            lookback window if ``None``.
        require_target: Whether days without enough target values are
            dropped. Disable it to forecast days that are not settled.
        strict: Raise instead of dropping days with too many missing
            inputs. Used when issuing production forecasts.
        group: Identifier stored in :attr:`SampleSet.groups`.

    Returns:
        The samples and a report of dropped days.

    Raises:
        DataError: If the grid misses series or has another resolution.
        DataAvailabilityError: If ``strict`` is set and a requested day
            lacks required inputs.
    """
    if grid.resolution_minutes != plan.resolution_minutes:
        raise DataError("Grid and plan resolutions differ.")
    values = grid.select(plan.series).values
    n_days, slots, n_series = values.shape
    lookback = plan.lookback_days
    if days is None:
        candidates = np.arange(lookback, n_days)
    else:
        candidates = np.array([grid.day_index(day) for day in days], dtype=int)
        too_early = candidates < lookback
        if too_early.any():
            if strict:
                first_day = grid.start + dt.timedelta(
                    days=int(candidates[too_early][0])
                )
                raise DataAvailabilityError(
                    f"Not enough history before {first_day}."
                )
            candidates = candidates[~too_early]
    report = BuildReport(candidates=len(candidates))

    lags = np.array([plan.lags[name] for name in plan.series])
    windows = np.stack([plan.windows[name] for name in plan.series], axis=-1)
    observed = np.isfinite(values)
    offsets = lookback - np.arange(lookback)
    available = offsets[:, None] >= lags[None, :]
    expected_past = available[None, :, None, :] & windows[None, None, :, :]

    past_days = candidates[:, None] - lookback + np.arange(lookback)[None, :]
    past = values[past_days].astype(np.float32)
    past_observed = observed[past_days]
    expected_count = expected_past.sum(axis=(1, 2))
    missing_past = (expected_past & ~past_observed).sum(axis=(1, 2))
    past_share = missing_past / np.maximum(expected_count, 1)
    past = np.where(expected_past & past_observed, past, np.nan)

    future_columns = np.flatnonzero(lags == 0)
    future = values[candidates][:, :, future_columns].astype(np.float32)
    future_windows = windows[:, future_columns]
    future_observed = observed[candidates][:, :, future_columns]
    future_share = (future_windows[None] & ~future_observed).sum(
        axis=1
    ) / np.maximum(future_windows.sum(axis=0), 1)
    future = np.where(future_windows[None] & future_observed, future, np.nan)

    target_window = windows[:, 0]
    target = values[candidates, :, 0].astype(np.float32)
    target_observed = observed[candidates, :, 0]
    target_share = (target_window[None] & ~target_observed).sum(axis=1) / max(
        int(target_window.sum()), 1
    )
    target = np.where(target_window[None] & target_observed, target, np.nan)

    past_bad = past_share > missing.max_missing_past_fraction
    future_bad = future_share > missing.max_missing_future_fraction
    target_bad = target_share > missing.max_missing_target_fraction
    keep = ~past_bad.any(axis=1) & ~future_bad.any(axis=1)
    if require_target:
        keep &= ~target_bad

    if strict and not keep.all():
        problems = []
        for row in np.flatnonzero(~keep):
            day = grid.start + dt.timedelta(days=int(candidates[row]))
            names = [plan.series[col] for col in np.flatnonzero(past_bad[row])]
            futures = [
                plan.series[future_columns[col]]
                for col in np.flatnonzero(future_bad[row])
            ]
            problems.append(
                f"{day}: missing history {names}, "
                f"missing for the day {futures}"
            )
        raise DataAvailabilityError(
            "Required inputs are not available. " + "; ".join(problems)
        )

    report.kept = int(keep.sum())
    report.dropped = {
        "missing_history": int(past_bad.any(axis=1).sum()),
        "missing_day_ahead_inputs": int(future_bad.any(axis=1).sum()),
        "missing_target": int(target_bad.sum()) if require_target else 0,
    }

    if plan.calendar:
        calendar = calendar_features(
            grid.dates,
            slots,
            plan.calendar,
            plan.holiday_calendar,
        ).astype(np.float32)
        past = np.concatenate([past, calendar[past_days]], axis=-1)
        future = np.concatenate([future, calendar[candidates]], axis=-1)

    kept = candidates[keep]
    dates = np.array(
        [
            np.datetime64(grid.start + dt.timedelta(days=int(i)), "D")
            for i in kept
        ],
        dtype="datetime64[D]",
    )
    samples = SampleSet(
        dates=dates,
        past=past[keep].reshape(len(kept), lookback * slots, -1),
        future=future[keep],
        target=target[keep],
        past_names=plan.past_names,
        future_names=plan.future_names,
        target_name=plan.target,
        resolution_minutes=plan.resolution_minutes,
        lookback_days=lookback,
        target_window=target_window.copy(),
        groups=np.full(len(kept), group, dtype=int),
    )
    if n_series and report.candidates:
        logger.debug("Built %d of %d samples", report.kept, report.candidates)
    return samples, report
