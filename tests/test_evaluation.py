"""Tests of the market metrics and of the figure set."""

from pathlib import Path

import numpy as np
import pytest

from tsre.evaluation import figures
from tsre.evaluation.metrics import (
    evaluate_forecasts,
    extreme_detection,
    price_regime_mae,
    rolling_mae,
    slot_bias,
    spread_decision,
    weekday_slot_mae,
)

DAYS = 28
SLOTS = 24


def synthetic() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build actual values, two forecasts and delivery days.

    Returns:
        Actual values, an accurate forecast, a poor forecast and the
        delivery days.
    """
    rng = np.random.default_rng(3)
    actual = rng.normal(100, 25, (DAYS, SLOTS))
    good = actual + rng.normal(0, 3, actual.shape)
    poor = actual + rng.normal(0, 12, actual.shape)
    days = np.arange(
        np.datetime64("2025-03-01"), np.datetime64("2025-03-01") + DAYS
    )
    return actual, good, poor, days


def test_slot_bias_detects_systematic_offset() -> None:
    """A constant offset shows up as bias with the same sign."""
    actual = np.full((DAYS, SLOTS), 50.0)
    forecast = actual + 4.0
    mask = np.ones(actual.shape, dtype=bool)
    np.testing.assert_allclose(slot_bias(actual, forecast, mask), 4.0)
    np.testing.assert_allclose(slot_bias(actual, actual - 2.0, mask), -2.0)


def test_weekday_slot_mae_shape_and_values() -> None:
    """The matrix has one row per weekday and one column per slot."""
    actual, good, _, _ = synthetic()
    mask = np.ones(actual.shape, dtype=bool)
    weekdays = np.arange(DAYS) % 7
    matrix = weekday_slot_mae(actual, good, mask, weekdays)
    assert matrix.shape == (7, SLOTS)
    assert np.isfinite(matrix).all()


def test_rolling_mae_blocks() -> None:
    """Delivery days are grouped into consecutive blocks."""
    actual, good, _, days = synthetic()
    mask = np.ones(actual.shape, dtype=bool)
    block = rolling_mae(days, actual, good, mask, window_days=7)
    assert len(block["mae"]) == 4
    assert block["first_day"][0] == "2025-03-01"
    assert all(np.isfinite(block["mae"]))


def test_price_regime_mae_buckets() -> None:
    """Every bucket reports its own error."""
    actual, good, _, _ = synthetic()
    mask = np.ones(actual.shape, dtype=bool)
    regimes = price_regime_mae(actual, good, mask)
    names = list(regimes)
    assert len(names) == 4
    assert names[0].startswith("low")
    assert names[2].startswith("high")
    counts = sum(regimes[name]["count"] for name in names[:3])
    assert counts == actual.size


def test_extreme_detection_counts_hits() -> None:
    """Spike detection counts hits, misses and false alarms."""
    actual = np.array([[10.0, 300.0, 20.0, 400.0]])
    forecast = np.array([[12.0, 280.0, 350.0, 30.0]])
    mask = np.ones(actual.shape, dtype=bool)
    result = extreme_detection(actual, forecast, mask, 200.0)
    assert result["occurred"] == 2
    assert result["predicted"] == 2
    assert result["hits"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    negative = extreme_detection(
        np.array([[-5.0, 3.0]]),
        np.array([[-1.0, -2.0]]),
        np.ones((1, 2), dtype=bool),
        0.0,
        above=False,
    )
    assert negative["hits"] == 1
    assert negative["recall"] == pytest.approx(1.0)


def test_spread_decision_rewards_correct_signs() -> None:
    """A perfect forecast captures the whole available gain."""
    actual = np.array([[110.0, 90.0, 105.0]])
    reference = np.array([[100.0, 100.0, 100.0]])
    mask = np.ones(actual.shape, dtype=bool)
    perfect = spread_decision(actual, actual, reference, mask)
    assert perfect["gain"] == pytest.approx(perfect["perfect_gain"])
    assert perfect["hit_rate"] == pytest.approx(1.0)
    inverted = spread_decision(actual, 200.0 - actual, reference, mask)
    assert inverted["gain"] < perfect["gain"]


def test_evaluation_contains_market_metrics() -> None:
    """The evaluation carries every metric the reports rely on."""
    actual, good, poor, days = synthetic()
    evaluation = evaluate_forecasts(
        actual,
        {"good": good, "naive_poor": poor},
        np.arange(DAYS) % 7,
        "naive_poor",
        days,
        poor,
    )
    for key in (
        "slot_mae",
        "slot_bias",
        "weekday_slot_mae",
        "price_regime_mae",
        "spikes",
        "negative_prices",
        "rolling_mae",
        "spike_threshold",
    ):
        assert key in evaluation
    assert "decision" in evaluation["summary"]["good"]
    assert evaluation["summary"]["good"]["rmae"] < 1.0


def test_figures_are_written(tmp_path: Path) -> None:
    """Every figure renders to a non-empty image."""
    actual, good, poor, days = synthetic()
    evaluation = evaluate_forecasts(
        actual,
        {"good": good, "naive_poor": poor},
        np.arange(DAYS) % 7,
        "naive_poor",
        days,
    )
    figures.plot_model_ranking(evaluation, tmp_path / "rank.png", "EUR/MWh")
    figures.plot_slot_mae(evaluation, tmp_path / "slot.png", "EUR/MWh")
    figures.plot_slot_bias(
        evaluation, "good", tmp_path / "bias.png", "EUR/MWh"
    )
    figures.plot_weekday_slot_heatmap(
        evaluation, "good", tmp_path / "heat.png", "EUR/MWh"
    )
    figures.plot_rolling_mae(evaluation, tmp_path / "rolling.png", "EUR/MWh")
    figures.plot_actual_vs_forecast(
        actual, {"good": good}, tmp_path / "scatter.png", "EUR/MWh"
    )
    figures.plot_relative_error_facets(
        {"DAM": {"good": 0.8, "naive_poor": 1.0}}, tmp_path / "facets.png"
    )
    figures.plot_training_history(
        [{"epoch": 1.0, "train_loss": 1.0, "valid_loss": 1.2}],
        tmp_path / "history.png",
    )
    for name in (
        "rank",
        "slot",
        "bias",
        "heat",
        "rolling",
        "scatter",
        "facets",
        "history",
    ):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000


def test_leading_names_keeps_the_reference() -> None:
    """Line charts show the best models and the reference benchmark."""
    actual, good, poor, days = synthetic()
    evaluation = evaluate_forecasts(
        actual,
        {"good": good, "second": good + 1.0, "naive_poor": poor},
        np.arange(DAYS) % 7,
        "naive_poor",
        days,
    )
    names = figures.leading_names(evaluation, 2, "naive_poor")
    assert names[0] == "good"
    assert "naive_poor" in names
    assert len(names) == 2
