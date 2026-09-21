"""Tests of splits, scaling and evaluation metrics."""

import numpy as np
import pytest

from tsre.config import BacktestConfig, SplitConfig
from tsre.data.scaling import SeriesScaler
from tsre.data.splits import chronological_split, walk_forward_folds
from tsre.errors import DataError
from tsre.evaluation.metrics import (
    diebold_mariano,
    evaluate_forecasts,
    point_metrics,
)

DATES = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-04-10"))


def test_chronological_split_by_dates() -> None:
    """Parts are consecutive and do not overlap."""
    masks = chronological_split(
        DATES,
        SplitConfig(
            train_end="2024-02-29",
            valid_end="2024-03-10",
            test_end="2024-03-31",
        ),
    )
    assert DATES[masks.train].max() == np.datetime64("2024-02-29")
    assert DATES[masks.valid].min() == np.datetime64("2024-03-01")
    assert DATES[masks.test].max() == np.datetime64("2024-03-31")
    assert not (masks.train & masks.valid).any()
    assert not (masks.valid & masks.test).any()


def test_chronological_split_by_fractions() -> None:
    """Fractions are applied to whole delivery days."""
    masks = chronological_split(
        DATES, SplitConfig(train_fraction=0.5, valid_fraction=0.2)
    )
    assert masks.train.sum() == 50
    assert masks.valid.sum() == 20
    assert DATES[masks.train].max() < DATES[masks.valid].min()


@pytest.mark.parametrize("window", ["expanding", "rolling"])
def test_walk_forward_never_trains_on_the_future(window: str) -> None:
    """Training and validation days all precede the fold's test days."""
    config = BacktestConfig(
        test_start="2024-03-01",
        test_end="2024-04-09",
        refit_every_days=10,
        window=window,
        rolling_window_days=30,
        validation_days=7,
    )
    folds = walk_forward_folds(DATES, config)
    assert len(folds) == 4
    covered = np.zeros(len(DATES), dtype=bool)
    for fold in folds:
        test_start = DATES[fold.test].min()
        assert DATES[fold.train | fold.valid].max() < test_start
        assert fold.valid.sum() == 7
        assert DATES[fold.valid].min() > DATES[fold.train].max()
        if window == "rolling":
            assert (fold.train | fold.valid).sum() <= 30
        covered |= fold.test
    assert DATES[covered].min() == np.datetime64("2024-03-01")
    assert covered.sum() == 40


def test_walk_forward_without_history_fails() -> None:
    """A backtest starting before the data has no usable fold."""
    with pytest.raises(DataError):
        walk_forward_folds(
            DATES,
            BacktestConfig(test_start="2023-01-01", test_end="2023-01-31"),
        )


@pytest.mark.parametrize(
    "method", ["none", "standard", "minmax", "robust", "asinh"]
)
def test_scaler_round_trip(method: str) -> None:
    """Scaling is invertible, keeps gaps and survives serialisation."""
    rng = np.random.default_rng(0)
    values = rng.normal(100, 40, (50, 24))
    values[3, 4] = np.nan
    values[10, 10] = -60.0
    scaler = SeriesScaler.fit(method, values)
    restored = SeriesScaler.from_dict(scaler.to_dict())
    scaled = restored.transform(values)
    assert np.isnan(scaled[3, 4])
    np.testing.assert_allclose(
        restored.inverse(scaled), values, equal_nan=True
    )


def test_point_metrics() -> None:
    """Metrics match hand calculations and ignore missing slots."""
    actual = np.array([[10.0, 20.0, np.nan]])
    forecast = np.array([[12.0, 16.0, 5.0]])
    metrics = point_metrics(actual, forecast)
    assert metrics["mae"] == pytest.approx(3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(10.0))
    assert metrics["bias"] == pytest.approx(-1.0)
    assert metrics["count"] == 2


def test_diebold_mariano_detects_better_forecast() -> None:
    """A clearly better forecast has a small p-value."""
    rng = np.random.default_rng(1)
    actual = rng.normal(100, 20, (80, 24))
    good = actual + rng.normal(0, 2, actual.shape)
    bad = actual + rng.normal(0, 10, actual.shape)
    mask = np.ones(actual.shape, dtype=bool)
    assert diebold_mariano(actual, good, bad, mask)["p_value"] < 0.01
    assert diebold_mariano(actual, bad, good, mask)["p_value"] > 0.99


def test_evaluation_uses_common_slots() -> None:
    """Forecasts are compared on the slots every forecast covers."""
    actual = np.ones((4, 24)) * 50
    first = actual + 1
    second = actual + 2
    second[0, :] = np.nan
    evaluation = evaluate_forecasts(
        actual, {"first": first, "second": second}, np.arange(4), "second"
    )
    assert evaluation["evaluated_days"] == 3
    assert evaluation["summary"]["first"]["rmae"] == pytest.approx(0.5)
    assert evaluation["summary"]["second"]["missing_forecast_slots"] == 24
