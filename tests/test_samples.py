"""Tests of sample construction and information availability."""

import datetime as dt

import numpy as np
import pytest

from tests.conftest import START, make_grid
from tsre.config import MissingDataConfig
from tsre.data.samples import build_samples, make_feature_plan
from tsre.errors import ConfigError, DataAvailabilityError
from tsre.markets import MarketCatalog
from tsre.timegrid import DailyGrid

NAMES = ["DAM", "IDA1", "IDA2", "IDA3", "res", "balancing"]


def day_encoded_grid(n_days: int = 30, resolution: int = 60) -> DailyGrid:
    """Grid whose values equal the index of their delivery day.

    Args:
        n_days: Number of days.
        resolution: Slot length.

    Returns:
        The grid.
    """
    slots = 1440 // resolution
    values = np.broadcast_to(
        np.arange(n_days, dtype=float)[:, None, None],
        (n_days, slots, len(NAMES)),
    ).copy()
    return DailyGrid(START, values, NAMES, resolution, "UTC")


@pytest.mark.parametrize("target", ["DAM", "IDA1", "IDA2", "IDA3"])
@pytest.mark.parametrize("resolution", [60, 15])
def test_no_unpublished_value_reaches_a_sample(
    catalog: MarketCatalog, target: str, resolution: int
) -> None:
    """Each observed input is published before the target's issuance."""
    grid = day_encoded_grid(resolution=resolution)
    plan = make_feature_plan(catalog, target, NAMES, [], None, resolution, 7)
    samples, _ = build_samples(
        grid, plan, MissingDataConfig(max_missing_past_fraction=1.0)
    )
    assert len(samples) > 0
    day_index = (samples.dates - np.datetime64(START)).astype(int)
    slots = samples.slots_per_day
    for column, name in enumerate(samples.past_names):
        lag = catalog.lag(target, name)
        values = samples.past[:, :, column].reshape(len(samples), 7, slots)
        newest = np.nanmax(values.reshape(len(samples), -1), axis=1)
        assert np.all(newest <= day_index - max(lag, 1)), name
    for column, name in enumerate(samples.future_names):
        assert catalog.lag(target, name) <= 0, name
        assert np.all(
            np.nanmax(samples.future[:, :, column], axis=1) == day_index
        )
    assert np.all(np.nanmax(samples.target, axis=1) == day_index)


def test_future_block_matches_the_availability_matrix(
    catalog: MarketCatalog,
) -> None:
    """Same-day inputs of each target follow the agreed matrix."""
    expected = {
        "DAM": ["res"],
        "IDA1": ["DAM", "res"],
        "IDA2": ["DAM", "IDA1", "res"],
        "IDA3": ["DAM", "IDA1", "IDA2", "res"],
    }
    for target, future in expected.items():
        plan = make_feature_plan(catalog, target, NAMES, [], None, 60, 7)
        assert sorted(plan.future_series) == sorted(future)


def test_balancing_prices_are_two_days_old(catalog: MarketCatalog) -> None:
    """Post-delivery series are masked for the last lookback day."""
    grid = day_encoded_grid()
    plan = make_feature_plan(
        catalog, "DAM", ["DAM", "balancing"], [], None, 60, 7
    )
    samples, _ = build_samples(grid, plan, MissingDataConfig())
    last_day = samples.past_day(1, "balancing")
    assert np.isnan(last_day).all()
    assert np.isfinite(samples.past_day(2, "balancing")).all()


def test_intraday_auction_three_window(catalog: MarketCatalog) -> None:
    """IDA3 targets exist only for the second half of the day."""
    grid = make_grid()
    plan = make_feature_plan(
        catalog, "IDA3", ["IDA3", "IDA2"], [], None, 60, 7
    )
    samples, report = build_samples(grid, plan, MissingDataConfig())
    assert report.dropped["missing_history"] == 0
    assert np.isnan(samples.target[:, :12]).all()
    assert np.isfinite(samples.target[:, 12:]).all()


def test_days_with_missing_targets_are_dropped(catalog: MarketCatalog) -> None:
    """A missing delivery day never becomes a training sample."""
    grid = make_grid()
    grid.values[20, 5, grid.series.index("DAM")] = np.nan
    plan = make_feature_plan(catalog, "DAM", ["DAM"], [], None, 60, 7)
    samples, report = build_samples(grid, plan, MissingDataConfig())
    assert np.datetime64(START + dt.timedelta(days=20)) not in samples.dates
    assert report.dropped["missing_target"] == 1


def test_missing_history_threshold(catalog: MarketCatalog) -> None:
    """Short gaps are masked, long gaps drop the day."""
    grid = make_grid()
    column = grid.series.index("IDA1")
    grid.values[30, :, column] = np.nan
    plan = make_feature_plan(catalog, "DAM", ["DAM", "IDA1"], [], None, 60, 7)
    lenient, _ = build_samples(
        grid, plan, MissingDataConfig(max_missing_past_fraction=0.2)
    )
    strict, report = build_samples(
        grid, plan, MissingDataConfig(max_missing_past_fraction=0.1)
    )
    assert len(lenient) == len(strict) + 7
    assert report.dropped["missing_history"] == 7


def test_strict_mode_reports_missing_inputs(catalog: MarketCatalog) -> None:
    """Production forecasts fail loudly when inputs are missing."""
    grid = make_grid()
    grid.values[40, :, grid.series.index("res")] = np.nan
    plan = make_feature_plan(catalog, "DAM", ["DAM", "res"], [], None, 60, 7)
    with pytest.raises(DataAvailabilityError, match="res"):
        build_samples(
            grid,
            plan,
            MissingDataConfig(),
            days=[START + dt.timedelta(days=40)],
            require_target=False,
            strict=True,
        )


def test_series_published_after_the_lookback_are_rejected(
    catalog: MarketCatalog,
) -> None:
    """A lookback below a series' lag is a configuration error."""
    with pytest.raises(ConfigError, match="lookback"):
        make_feature_plan(
            catalog, "DAM", ["DAM", "balancing"], [], None, 60, 1
        )


def test_calendar_features_and_shapes(catalog: MarketCatalog) -> None:
    """Calendar columns are added to both blocks at any resolution."""
    grid = make_grid(resolution=15)
    plan = make_feature_plan(
        catalog, "IDA1", ["IDA1", "DAM"], ["slot", "weekend"], None, 15, 3
    )
    samples, _ = build_samples(grid, plan, MissingDataConfig())
    assert samples.past.shape[1:] == (3 * 96, 5)
    assert samples.future.shape[1:] == (96, 4)
    assert samples.future_names == [
        "DAM",
        "cal_slot_sin",
        "cal_slot_cos",
        "cal_weekend",
    ]


def test_subset_and_concatenate(catalog: MarketCatalog) -> None:
    """Sample sets can be sliced and joined."""
    plan = make_feature_plan(catalog, "DAM", ["DAM"], [], None, 60, 7)
    samples, _ = build_samples(make_grid(), plan, MissingDataConfig())
    first = samples.subset(np.arange(10))
    second = samples.subset(np.arange(10, 20))
    joined = type(samples).concatenate([first, second])
    assert len(joined) == 20
    np.testing.assert_array_equal(joined.target, samples.target[:20])
