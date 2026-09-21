"""Tests of the delivery day grid and DST handling."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tsre.errors import DataError
from tsre.timegrid import build_grid, skipped_slot_mask, slot_timestamps

TIMEZONE = "Europe/Brussels"


def _frame(
    start: str, periods: int, freq: str, values: np.ndarray, name: str = "DAM"
) -> pd.DataFrame:
    """Build a wall-clock frame.

    Args:
        start: First timestamp.
        periods: Number of rows.
        freq: Pandas frequency.
        values: Column values.
        name: Column name.

    Returns:
        Frame indexed by naive timestamps.
    """
    index = pd.date_range(start, periods=periods, freq=freq)
    return pd.DataFrame({name: values}, index=index)


def test_quarter_hours_are_averaged_into_hours() -> None:
    """Fifteen minute data is averaged into hourly slots."""
    frame = _frame("2024-01-01", 96, "15min", np.arange(96, dtype=float))
    grid, _ = build_grid([frame], 60, TIMEZONE)
    assert grid.values.shape == (1, 24, 1)
    assert grid.values[0, 0, 0] == pytest.approx(1.5)
    assert grid.values[0, 23, 0] == pytest.approx(93.5)


def test_hours_are_repeated_into_quarter_hours() -> None:
    """Hourly data is repeated across the quarter hours it covers."""
    frame = _frame("2024-01-01", 24, "h", np.arange(24, dtype=float))
    grid, _ = build_grid([frame], 15, TIMEZONE)
    assert grid.values.shape == (1, 96, 1)
    assert np.all(grid.values[0, 4:8, 0] == 1.0)


def test_autumn_repeated_hour_is_averaged() -> None:
    """The repeated wall-clock hour of the autumn change is averaged."""
    stamps = pd.to_datetime(
        [
            "2024-10-27 01:00",
            "2024-10-27 02:00",
            "2024-10-27 02:00",
            "2024-10-27 03:00",
        ]
    )
    frame = pd.DataFrame({"DAM": [1.0, 10.0, 20.0, 3.0]}, index=stamps)
    grid, report = build_grid([frame], 60, TIMEZONE, dt.date(2024, 10, 27))
    assert grid.values[0, 2, 0] == pytest.approx(15.0)
    assert report.frames[0]["duplicate_timestamps"] == 1


def test_spring_skipped_hour_is_interpolated() -> None:
    """The wall-clock hour skipped in spring is filled and flagged."""
    stamps = pd.date_range("2024-03-31 00:00", periods=24, freq="h").delete(2)
    frame = pd.DataFrame(
        {"DAM": np.arange(23, dtype=float) * 2.0}, index=stamps
    )
    grid, report = build_grid([frame], 60, TIMEZONE)
    assert grid.values[0, 2, 0] == pytest.approx(3.0)
    assert grid.interpolated[0, 2, 0]
    assert report.dst_interpolated["DAM"] == 1


def test_other_gaps_stay_missing() -> None:
    """Ordinary gaps are not filled."""
    stamps = pd.date_range("2024-01-01", periods=24, freq="h").delete(5)
    frame = pd.DataFrame({"DAM": np.ones(23)}, index=stamps)
    grid, _ = build_grid([frame], 60, TIMEZONE)
    assert np.isnan(grid.values[0, 5, 0])


def test_earlier_frames_take_precedence() -> None:
    """Later frames only fill values missing in earlier frames."""
    first = _frame(
        "2024-01-01", 24, "h", np.where(np.arange(24) < 12, 1.0, np.nan)
    )
    second = _frame("2024-01-01", 24, "h", np.full(24, 2.0))
    grid, _ = build_grid([first, second], 60, "UTC")
    assert np.all(grid.values[0, :12, 0] == 1.0)
    assert np.all(grid.values[0, 12:, 0] == 2.0)


def test_incompatible_resolution_is_rejected() -> None:
    """Resolutions that are not multiples of each other fail."""
    frame = _frame("2024-01-01", 48, "45min", np.ones(48))
    with pytest.raises(DataError, match="multiple"):
        build_grid([frame], 60, "UTC")


@pytest.mark.parametrize(
    ("day", "resolution", "rows"),
    [
        (dt.date(2024, 3, 31), 60, 23),
        (dt.date(2024, 10, 27), 60, 25),
        (dt.date(2024, 3, 31), 15, 92),
        (dt.date(2024, 10, 27), 15, 100),
        (dt.date(2024, 6, 1), 15, 96),
    ],
)
def test_slot_timestamps_follow_the_clock(
    day: dt.date, resolution: int, rows: int
) -> None:
    """Forecast slots map to the real number of delivery intervals."""
    stamps = slot_timestamps(day, resolution, TIMEZONE)
    assert len(stamps) == rows
    assert stamps["timestamp_utc"].is_monotonic_increasing
    assert stamps["timestamp_utc"].is_unique


def test_skipped_slot_mask_marks_spring_hour() -> None:
    """Only the non-existent wall-clock hour is flagged."""
    mask = skipped_slot_mask(dt.date(2024, 3, 31), 1, 60, TIMEZONE)
    assert mask.sum() == 1
    assert mask[0, 2]


def test_grid_extension_and_clipping() -> None:
    """Grids can be padded for forecasting and clipped to a range."""
    frame = _frame("2024-01-01", 48, "h", np.ones(48))
    grid, _ = build_grid([frame], 60, "UTC")
    extended = grid.extend_to(dt.date(2024, 1, 5))
    assert extended.n_days == 5
    assert np.isnan(extended.values[4]).all()
    clipped = extended.clip_days(dt.date(2024, 1, 2), dt.date(2024, 1, 3))
    assert clipped.start == dt.date(2024, 1, 2)
    assert clipped.n_days == 2
