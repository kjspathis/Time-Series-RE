"""Fixed-size delivery day grids built from wall-clock time series.

Markets settle prices per delivery day in local market time. Days with
a daylight saving time change have 23 or 25 hours, which breaks fixed
size models. The grid stores every series as an array of shape
``(days, slots_per_day, series)`` where the slot length is configurable
(15, 30 or 60 minutes):

* finer source data is averaged into slots and coarser source data is
  repeated across the slots it covers,
* repeated wall-clock slots of the autumn change are averaged,
* the wall-clock slots skipped in spring are linearly interpolated,
* every other gap is kept as ``NaN`` so that callers decide explicitly
  how to treat missing data.

Forecasts on the grid are mapped back to time zone aware timestamps by
:func:`slot_timestamps`, which drops skipped slots and duplicates the
repeated ones.
"""

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tsre.errors import DataError

logger = logging.getLogger(__name__)

MINUTES_PER_DAY = 1440


@dataclass
class DailyGrid:
    """Series arranged by delivery day and slot.

    Attributes:
        start: First delivery day.
        values: Array of shape ``(days, slots_per_day, series)`` with
            ``NaN`` for missing values.
        series: Series names in the order of the last axis.
        resolution_minutes: Slot length.
        timezone: IANA time zone of the wall clock.
        interpolated: Boolean array of the same shape as ``values``
            flagging values interpolated over skipped DST slots. An
            empty array is replaced by an all ``False`` array.
    """

    start: dt.date
    values: np.ndarray
    series: list[str]
    resolution_minutes: int
    timezone: str
    interpolated: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=bool)
    )

    def __post_init__(self) -> None:
        """Validate array dimensions against the metadata.

        Raises:
            DataError: If the array does not match the metadata.
        """
        if self.values.ndim != 3:
            raise DataError("Grid values must have three dimensions.")
        if self.values.shape[1] != self.slots_per_day:
            raise DataError(
                f"Grid has {self.values.shape[1]} slots per day, expected "
                f"{self.slots_per_day} for {self.resolution_minutes} minutes."
            )
        if self.values.shape[2] != len(self.series):
            raise DataError("Grid series names do not match the values.")
        if len(set(self.series)) != len(self.series):
            raise DataError("Grid series names must be unique.")
        if self.interpolated.shape != self.values.shape:
            if self.interpolated.size:
                raise DataError("Interpolation flags do not match values.")
            self.interpolated = np.zeros(self.values.shape, dtype=bool)

    @property
    def slots_per_day(self) -> int:
        """Number of slots in one delivery day."""
        return MINUTES_PER_DAY // self.resolution_minutes

    @property
    def n_days(self) -> int:
        """Number of delivery days."""
        return int(self.values.shape[0])

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Delivery days as a daily index."""
        return pd.date_range(self.start, periods=self.n_days, freq="D")

    @property
    def end(self) -> dt.date:
        """Last delivery day."""
        return self.start + dt.timedelta(days=self.n_days - 1)

    def day_index(self, day: dt.date) -> int:
        """Position of a delivery day in the grid.

        Args:
            day: Delivery day.

        Returns:
            Zero based day index.

        Raises:
            DataError: If the day is outside the grid.
        """
        index = (day - self.start).days
        if not 0 <= index < self.n_days:
            raise DataError(
                f"Day {day} is outside the grid {self.start}..{self.end}."
            )
        return index

    def column(self, name: str) -> np.ndarray:
        """Values of one series.

        Args:
            name: Series name.

        Returns:
            Array of shape ``(days, slots_per_day)``.

        Raises:
            DataError: If the series is not in the grid.
        """
        return self.values[:, :, self._position(name)]

    def _position(self, name: str) -> int:
        """Position of a series on the last axis.

        Args:
            name: Series name.

        Returns:
            Index of the series.

        Raises:
            DataError: If the series is not in the grid.
        """
        try:
            return self.series.index(name)
        except ValueError as error:
            raise DataError(
                f"Series '{name}' is not available. "
                f"Available series: {self.series}."
            ) from error

    def select(self, names: Sequence[str]) -> "DailyGrid":
        """Keep a subset of series in the given order.

        Args:
            names: Series names.

        Returns:
            A new grid with the selected series.
        """
        positions = [self._position(name) for name in names]
        return DailyGrid(
            start=self.start,
            values=self.values[:, :, positions],
            series=list(names),
            resolution_minutes=self.resolution_minutes,
            timezone=self.timezone,
            interpolated=self.interpolated[:, :, positions],
        )

    def clip_days(
        self, first: dt.date | None, last: dt.date | None
    ) -> "DailyGrid":
        """Restrict the grid to an inclusive range of delivery days.

        Args:
            first: First day to keep, the grid start if ``None``.
            last: Last day to keep, the grid end if ``None``.

        Returns:
            A new grid covering the requested days.

        Raises:
            DataError: If the range does not overlap the grid.
        """
        first = max(first or self.start, self.start)
        last = min(last or self.end, self.end)
        if first > last:
            raise DataError(
                "Requested days do not overlap the data "
                f"{self.start}..{self.end}."
            )
        begin = (first - self.start).days
        stop = (last - self.start).days + 1
        return DailyGrid(
            start=first,
            values=self.values[begin:stop],
            series=list(self.series),
            resolution_minutes=self.resolution_minutes,
            timezone=self.timezone,
            interpolated=self.interpolated[begin:stop],
        )

    def extend_to(self, last: dt.date) -> "DailyGrid":
        """Append empty delivery days up to a given day.

        Args:
            last: Last delivery day of the extended grid.

        Returns:
            The grid itself if it already covers ``last``, otherwise a
            new grid padded with ``NaN``.
        """
        missing = (last - self.end).days
        if missing <= 0:
            return self
        pad = np.full((missing, self.slots_per_day, len(self.series)), np.nan)
        return DailyGrid(
            start=self.start,
            values=np.concatenate([self.values, pad], axis=0),
            series=list(self.series),
            resolution_minutes=self.resolution_minutes,
            timezone=self.timezone,
            interpolated=np.concatenate(
                [self.interpolated, np.zeros(pad.shape, dtype=bool)], axis=0
            ),
        )

    def to_frame(self) -> pd.DataFrame:
        """Flatten the grid into a table with wall-clock timestamps.

        Returns:
            Frame indexed by wall-clock slot start with one column per
            series.
        """
        index = pd.date_range(
            self.start,
            periods=self.n_days * self.slots_per_day,
            freq=f"{self.resolution_minutes}min",
        )
        flat = self.values.reshape(-1, len(self.series))
        return pd.DataFrame(flat, index=index, columns=self.series)


@dataclass
class GridReport:
    """Summary of the transformations applied while building a grid.

    Attributes:
        frames: Per input frame statistics.
        dst_interpolated: Interpolated DST slots per series.
        missing_share: Share of missing values per series.
    """

    frames: list[dict[str, Any]] = field(default_factory=list)
    dst_interpolated: dict[str, int] = field(default_factory=dict)
    missing_share: dict[str, float] = field(default_factory=dict)


def infer_resolution_minutes(index: pd.DatetimeIndex) -> int:
    """Infer the sampling interval of a timestamp index.

    Args:
        index: Timestamps, possibly unsorted and with duplicates.

    Returns:
        The most frequent positive spacing in minutes.

    Raises:
        DataError: If fewer than two distinct timestamps exist.
    """
    unique = index.unique().sort_values()
    if len(unique) < 2:
        raise DataError("At least two timestamps are needed to infer spacing.")
    steps = pd.Series(unique[1:] - unique[:-1]).dt.total_seconds() / 60.0
    return int(round(float(steps.mode().iloc[0])))


def _slot_table(
    frame: pd.DataFrame, resolution_minutes: int
) -> tuple[pd.DataFrame, int]:
    """Aggregate or expand one frame into day and slot rows.

    Args:
        frame: Numeric frame indexed by naive wall-clock timestamps.
        resolution_minutes: Target slot length.

    Returns:
        A frame indexed by ``(day, slot)`` and the native resolution.

    Raises:
        DataError: If the native and target resolutions are not
            multiples of each other.
    """
    native = infer_resolution_minutes(frame.index)
    minute = frame.index.hour * 60 + frame.index.minute
    day = frame.index.normalize()
    if native <= resolution_minutes:
        if resolution_minutes % native:
            raise DataError(
                f"Resolution {resolution_minutes} min is not a multiple of "
                f"the native {native} min."
            )
        keys = pd.MultiIndex.from_arrays(
            [day, minute // resolution_minutes], names=["day", "slot"]
        )
        table = frame.set_axis(keys).groupby(level=["day", "slot"]).mean()
        return table, native
    if native % resolution_minutes:
        raise DataError(
            f"Native resolution {native} min is not a multiple of "
            f"{resolution_minutes} min."
        )
    factor = native // resolution_minutes
    keys = pd.MultiIndex.from_arrays(
        [day, minute // native], names=["day", "slot"]
    )
    coarse = frame.set_axis(keys).groupby(level=["day", "slot"]).mean()
    repeated = coarse.loc[coarse.index.repeat(factor)]
    offsets = np.tile(np.arange(factor), len(coarse))
    slots = (
        repeated.index.get_level_values("slot").to_numpy() * factor + offsets
    )
    repeated.index = pd.MultiIndex.from_arrays(
        [repeated.index.get_level_values("day"), slots], names=["day", "slot"]
    )
    return repeated, native


def skipped_slot_mask(
    start: dt.date, n_days: int, resolution_minutes: int, timezone: str
) -> np.ndarray:
    """Flag wall-clock slots that do not exist because of DST.

    Args:
        start: First delivery day.
        n_days: Number of delivery days.
        resolution_minutes: Slot length.
        timezone: IANA time zone.

    Returns:
        Boolean array of shape ``(n_days, slots_per_day)``.
    """
    slots = MINUTES_PER_DAY // resolution_minutes
    walls = pd.date_range(
        start, periods=n_days * slots, freq=f"{resolution_minutes}min"
    )
    localized = walls.tz_localize(
        timezone,
        ambiguous=np.ones(len(walls), dtype=bool),
        nonexistent="NaT",
    )
    return np.asarray(localized.isna()).reshape(n_days, slots)


def build_grid(
    frames: Sequence[pd.DataFrame],
    resolution_minutes: int,
    timezone: str,
    first_day: dt.date | None = None,
    last_day: dt.date | None = None,
) -> tuple[DailyGrid, GridReport]:
    """Merge wall-clock frames into a delivery day grid.

    Args:
        frames: Numeric frames indexed by naive wall-clock timestamps.
            Earlier frames take precedence, later frames only fill
            values that are still missing.
        resolution_minutes: Slot length of the grid.
        timezone: IANA time zone of the wall clock.
        first_day: Optional first delivery day of the grid.
        last_day: Optional last delivery day of the grid.

    Returns:
        The grid and a report of the applied transformations.

    Raises:
        DataError: If no data is provided or resolutions are
            incompatible.
    """
    if MINUTES_PER_DAY % resolution_minutes:
        raise DataError("The resolution must divide a day into whole slots.")
    usable = [frame for frame in frames if not frame.empty]
    if not usable:
        raise DataError("No data rows were loaded.")
    series: list[str] = []
    for frame in usable:
        series.extend(name for name in frame.columns if name not in series)
    begin = first_day or min(frame.index.min().date() for frame in usable)
    finish = last_day or max(frame.index.max().date() for frame in usable)
    if begin > finish:
        raise DataError(f"Empty day range {begin}..{finish}.")
    n_days = (finish - begin).days + 1
    slots = MINUTES_PER_DAY // resolution_minutes
    values = np.full((n_days, slots, len(series)), np.nan)
    report = GridReport()
    origin = pd.Timestamp(begin)
    for number, frame in enumerate(usable):
        duplicates = int(frame.index.duplicated().sum())
        table, native = _slot_table(frame, resolution_minutes)
        day_positions = (
            table.index.get_level_values("day") - origin
        ).days.to_numpy()
        slot_positions = table.index.get_level_values("slot").to_numpy()
        inside = (day_positions >= 0) & (day_positions < n_days)
        for name in table.columns:
            column = series.index(name)
            source = table[name].to_numpy(dtype=float)[inside]
            rows = day_positions[inside]
            cols = slot_positions[inside]
            current = values[rows, cols, column]
            fill = np.isnan(current) & ~np.isnan(source)
            values[rows[fill], cols[fill], column] = source[fill]
        report.frames.append(
            {
                "frame": number,
                "rows": len(frame),
                "columns": list(map(str, frame.columns)),
                "native_resolution_minutes": native,
                "duplicate_timestamps": duplicates,
                "first_timestamp": str(frame.index.min()),
                "last_timestamp": str(frame.index.max()),
            }
        )
    interpolated = _interpolate_skipped_slots(
        values, begin, resolution_minutes, timezone
    )
    for position, name in enumerate(series):
        report.dst_interpolated[name] = int(interpolated[:, :, position].sum())
        report.missing_share[name] = float(
            np.isnan(values[:, :, position]).mean()
        )
    grid = DailyGrid(
        start=begin,
        values=values,
        series=series,
        resolution_minutes=resolution_minutes,
        timezone=timezone,
        interpolated=interpolated,
    )
    return grid, report


def _interpolate_skipped_slots(
    values: np.ndarray, start: dt.date, resolution_minutes: int, timezone: str
) -> np.ndarray:
    """Fill non-existent DST slots in place by linear interpolation.

    Args:
        values: Grid values, modified in place.
        start: First delivery day.
        resolution_minutes: Slot length.
        timezone: IANA time zone.

    Returns:
        Boolean array flagging the filled values.
    """
    n_days, slots, n_series = values.shape
    skipped = skipped_slot_mask(start, n_days, resolution_minutes, timezone)
    filled = np.zeros(values.shape, dtype=bool)
    if not skipped.any():
        return filled
    flat_skipped = skipped.reshape(-1)
    flat = values.reshape(n_days * slots, n_series)
    for position in range(n_series):
        column = pd.Series(flat[:, position])
        targets = flat_skipped & column.isna().to_numpy()
        if not targets.any():
            continue
        interpolated = column.interpolate(
            method="linear", limit_area="inside"
        ).to_numpy()
        usable = targets & ~np.isnan(interpolated)
        flat[usable, position] = interpolated[usable]
        filled.reshape(n_days * slots, n_series)[usable, position] = True
    return filled


def slot_timestamps(
    day: dt.date, resolution_minutes: int, timezone: str
) -> pd.DataFrame:
    """Map the slots of a delivery day to real timestamps.

    Args:
        day: Delivery day.
        resolution_minutes: Slot length.
        timezone: IANA time zone.

    Returns:
        Frame with columns ``slot``, ``timestamp_local`` and
        ``timestamp_utc`` ordered in time. Skipped DST slots are
        omitted and repeated slots appear twice.
    """
    slots = MINUTES_PER_DAY // resolution_minutes
    walls = pd.date_range(day, periods=slots, freq=f"{resolution_minutes}min")
    summer = walls.tz_localize(
        timezone, ambiguous=np.ones(slots, dtype=bool), nonexistent="NaT"
    )
    winter = walls.tz_localize(
        timezone, ambiguous=np.zeros(slots, dtype=bool), nonexistent="NaT"
    )
    records = []
    for slot in range(slots):
        if pd.isna(summer[slot]):
            continue
        records.append((slot, summer[slot]))
        if winter[slot] != summer[slot]:
            records.append((slot, winter[slot]))
    frame = pd.DataFrame(records, columns=["slot", "timestamp_local"])
    frame["timestamp_utc"] = frame["timestamp_local"].dt.tz_convert("UTC")
    return frame.sort_values("timestamp_utc", ignore_index=True)
