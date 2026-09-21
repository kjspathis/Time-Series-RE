"""Forecast accuracy metrics in market units.

All metrics ignore slots where the actual value or the forecast is
missing. Metrics of several forecasts that are compared with each other
should be computed on a common set of slots, see
:func:`common_mask`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

SMAPE_EPSILON = 1e-9
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def common_mask(
    actual: np.ndarray, forecasts: Mapping[str, np.ndarray]
) -> np.ndarray:
    """Slots where the actual value and every forecast are present.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecasts: Forecasts of the same shape by name.

    Returns:
        Boolean mask of shape ``(days, slots)``.
    """
    mask = np.isfinite(actual)
    for forecast in forecasts.values():
        mask &= np.isfinite(forecast)
    return mask


def point_metrics(
    actual: np.ndarray, forecast: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Mean absolute error, root mean squared error, sMAPE and bias.

    Args:
        actual: Actual values.
        forecast: Forecast values of the same shape.
        mask: Optional slots to evaluate, all present slots if ``None``.

    Returns:
        Metric values. sMAPE is expressed in percent.
    """
    valid = np.isfinite(actual) & np.isfinite(forecast)
    if mask is not None:
        valid &= mask
    count = int(valid.sum())
    if count == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "smape": np.nan,
            "bias": np.nan,
            "count": 0,
        }
    errors = forecast[valid] - actual[valid]
    denominator = (
        np.abs(actual[valid]) + np.abs(forecast[valid]) + SMAPE_EPSILON
    )
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "smape": float(100.0 * np.mean(2.0 * np.abs(errors) / denominator)),
        "bias": float(np.mean(errors)),
        "count": count,
    }


def slot_mae(
    actual: np.ndarray, forecast: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Mean absolute error of every delivery slot.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.

    Returns:
        Array with one value per slot, ``NaN`` for empty slots.
    """
    errors = np.where(mask, np.abs(forecast - actual), np.nan)
    with np.errstate(invalid="ignore"):
        counts = mask.sum(axis=0)
        totals = np.nansum(errors, axis=0)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def weekday_mae(
    actual: np.ndarray,
    forecast: np.ndarray,
    mask: np.ndarray,
    weekdays: np.ndarray,
) -> dict[str, float]:
    """Mean absolute error by weekday of the delivery day.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.
        weekdays: Weekday of every day, Monday being zero.

    Returns:
        Mean absolute error per weekday name.
    """
    result = {}
    for number, label in enumerate(WEEKDAYS):
        rows = weekdays == number
        result[label] = point_metrics(
            actual[rows], forecast[rows], mask[rows]
        )["mae"]
    return result


def diebold_mariano(
    actual: np.ndarray,
    forecast: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    power: int = 1,
) -> dict[str, float]:
    """Multivariate Diebold-Mariano test on daily loss differentials.

    Following Lago et al. (2021) the daily loss of a forecast is the
    mean absolute (``power=1``) or squared (``power=2``) error over the
    slots of the day. The one-sided test has the null hypothesis that
    ``forecast`` is not more accurate than ``reference``.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecast under test.
        reference: Reference forecast.
        mask: Slots to evaluate.
        power: 1 for absolute and 2 for squared errors.

    Returns:
        Test statistic, one-sided p-value and number of days.
    """
    days = mask.any(axis=1)
    if days.sum() < 3:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
            "days": int(days.sum()),
        }
    weights = mask[days].astype(float)
    counts = weights.sum(axis=1)
    loss_a = np.abs(np.nan_to_num(forecast[days] - actual[days])) ** power
    loss_b = np.abs(np.nan_to_num(reference[days] - actual[days])) ** power
    differential = ((loss_a - loss_b) * weights).sum(axis=1) / counts
    spread = differential.std(ddof=1)
    if spread == 0:
        return {"statistic": 0.0, "p_value": 0.5, "days": int(days.sum())}
    statistic = differential.mean() / (spread / np.sqrt(len(differential)))
    return {
        "statistic": float(statistic),
        "p_value": float(stats.norm.cdf(statistic)),
        "days": int(days.sum()),
    }


def slot_bias(
    actual: np.ndarray, forecast: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Mean signed error of every delivery slot.

    A slot with a persistent sign is a systematic over- or
    under-forecast that can be corrected.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.

    Returns:
        Array with one value per slot, ``NaN`` for empty slots.
    """
    errors = np.where(mask, forecast - actual, np.nan)
    counts = mask.sum(axis=0)
    totals = np.nansum(errors, axis=0)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def weekday_slot_mae(
    actual: np.ndarray,
    forecast: np.ndarray,
    mask: np.ndarray,
    weekdays: np.ndarray,
) -> np.ndarray:
    """Mean absolute error for every weekday and delivery slot.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.
        weekdays: Weekday of every day, Monday being zero.

    Returns:
        Array of shape ``(7, slots)`` with ``NaN`` where nothing was
        evaluated.
    """
    result = np.full((len(WEEKDAYS), actual.shape[1]), np.nan)
    for number in range(len(WEEKDAYS)):
        rows = weekdays == number
        if rows.any():
            result[number] = slot_mae(actual[rows], forecast[rows], mask[rows])
    return result


def rolling_mae(
    dates: np.ndarray,
    actual: np.ndarray,
    forecast: np.ndarray,
    mask: np.ndarray,
    window_days: int = 7,
) -> dict[str, list[Any]]:
    """Mean absolute error of consecutive blocks of delivery days.

    Rising blocks show that a model is drifting away from the current
    market regime and needs refitting or new inputs.

    Args:
        dates: Delivery days of the rows.
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.
        window_days: Delivery days per block.

    Returns:
        First day and mean absolute error of every block.
    """
    order = np.argsort(dates)
    days, values = [], []
    for start in range(0, len(order), window_days):
        block = order[start : start + window_days]
        metrics = point_metrics(actual[block], forecast[block], mask[block])
        days.append(str(np.asarray(dates)[block][0]))
        values.append(metrics["mae"])
    return {"first_day": days, "mae": values}


def price_regime_mae(
    actual: np.ndarray,
    forecast: np.ndarray,
    mask: np.ndarray,
    quantiles: Sequence[float] = (0.1, 0.9),
) -> dict[str, dict[str, float]]:
    """Accuracy in low, normal and high price hours.

    Models that only work in calm hours are visible here: the high
    price bucket is where trading losses are made.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.
        quantiles: Lower and upper quantile of the actual prices that
            separate the buckets.

    Returns:
        Metrics per bucket, with the price limits of each bucket.
    """
    present = mask & np.isfinite(actual) & np.isfinite(forecast)
    if not present.any():
        return {}
    low, high = np.quantile(actual[present], quantiles)
    middle = (actual >= low) & (actual <= high)
    buckets = {
        f"low (< {low:.1f})": actual < low,
        f"normal ({low:.1f} to {high:.1f})": middle,
        f"high (> {high:.1f})": actual > high,
        "negative": actual < 0,
    }
    return {
        name: point_metrics(actual, forecast, present & selection)
        for name, selection in buckets.items()
    }


def extreme_detection(
    actual: np.ndarray,
    forecast: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    above: bool = True,
) -> dict[str, float]:
    """Precision and recall of extreme price hours.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecast: Forecasts of the same shape.
        mask: Slots to evaluate.
        threshold: Price that defines an extreme hour.
        above: Detect hours above the threshold, otherwise below.

    Returns:
        Counts, precision, recall and F1 score.
    """
    present = mask & np.isfinite(actual) & np.isfinite(forecast)
    if above:
        actual_events = present & (actual > threshold)
        forecast_events = present & (forecast > threshold)
    else:
        actual_events = present & (actual < threshold)
        forecast_events = present & (forecast < threshold)
    hits = int((actual_events & forecast_events).sum())
    predicted = int(forecast_events.sum())
    occurred = int(actual_events.sum())
    precision = hits / predicted if predicted else np.nan
    recall = hits / occurred if occurred else np.nan
    denominator = precision + recall
    return {
        "threshold": float(threshold),
        "occurred": occurred,
        "predicted": predicted,
        "hits": hits,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / denominator)
        if denominator
        else np.nan,
    }


def spread_decision(
    actual: np.ndarray,
    forecast: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Value of choosing an auction with the forecast.

    A seller with one unit of energy can sell it in the auction that
    already cleared, at ``reference``, or wait for the auction being
    forecast. Waiting is chosen whenever the forecast is above the
    reference. The metric is the realised gain over always selling at
    the reference, in price units per unit of energy, and the share of
    hours in which the sign of the spread was called correctly.

    Args:
        actual: Actual prices of the forecast auction.
        forecast: Forecast prices of that auction.
        reference: Prices of the auction that already cleared.
        mask: Slots to evaluate.

    Returns:
        Realised gain, the gain of a perfect forecast and the share of
        correctly signed spreads.
    """
    present = (
        mask
        & np.isfinite(actual)
        & np.isfinite(forecast)
        & np.isfinite(reference)
    )
    if not present.any():
        return {"gain": np.nan, "perfect_gain": np.nan, "hit_rate": np.nan}
    realised = actual[present] - reference[present]
    expected = forecast[present] - reference[present]
    waits = expected > 0
    return {
        "gain": float(np.mean(np.where(waits, realised, 0.0))),
        "perfect_gain": float(np.mean(np.maximum(realised, 0.0))),
        "hit_rate": float(np.mean(np.sign(expected) == np.sign(realised))),
    }


def evaluate_forecasts(
    actual: np.ndarray,
    forecasts: Mapping[str, np.ndarray],
    weekdays: np.ndarray,
    reference: str | None,
    dates: np.ndarray | None = None,
    reference_prices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare several forecasts on their common slots.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecasts: Forecasts by name.
        weekdays: Weekday of every day, Monday being zero.
        reference: Name of the reference forecast for relative MAE and
            Diebold-Mariano tests.
        dates: Delivery days, needed for the rolling error.
        reference_prices: Prices of the auction that already cleared,
            needed for the auction decision metric.

    Returns:
        Summary, per-slot, per-weekday, regime, extreme, rolling and
        decision metrics for every forecast.
    """
    mask = common_mask(actual, forecasts)
    summary: dict[str, Any] = {}
    for name, forecast in forecasts.items():
        metrics: dict[str, Any] = point_metrics(actual, forecast, mask)
        if reference is not None and reference in forecasts:
            reference_mae = point_metrics(actual, forecasts[reference], mask)[
                "mae"
            ]
            metrics["rmae"] = (
                float(metrics["mae"] / reference_mae)
                if reference_mae
                else np.nan
            )
            if name != reference:
                test = diebold_mariano(
                    actual, forecast, forecasts[reference], mask
                )
                metrics["dm_statistic"] = test["statistic"]
                metrics["dm_p_value"] = test["p_value"]
        metrics["missing_forecast_slots"] = int(
            (np.isfinite(actual) & ~np.isfinite(forecast)).sum()
        )
        if reference_prices is not None:
            metrics["decision"] = spread_decision(
                actual, forecast, reference_prices, mask
            )
        summary[name] = metrics
    finite = actual[mask & np.isfinite(actual)]
    spike_threshold = float(np.quantile(finite, 0.95)) if finite.size else 0.0
    evaluation: dict[str, Any] = {
        "evaluated_slots": int(mask.sum()),
        "evaluated_days": int(mask.any(axis=1).sum()),
        "reference": reference,
        "spike_threshold": spike_threshold,
        "summary": summary,
        "slot_mae": {
            name: slot_mae(actual, forecast, mask).tolist()
            for name, forecast in forecasts.items()
        },
        "slot_bias": {
            name: slot_bias(actual, forecast, mask).tolist()
            for name, forecast in forecasts.items()
        },
        "weekday_mae": {
            name: weekday_mae(actual, forecast, mask, weekdays)
            for name, forecast in forecasts.items()
        },
        "weekday_slot_mae": {
            name: weekday_slot_mae(actual, forecast, mask, weekdays).tolist()
            for name, forecast in forecasts.items()
        },
        "price_regime_mae": {
            name: price_regime_mae(actual, forecast, mask)
            for name, forecast in forecasts.items()
        },
        "spikes": {
            name: extreme_detection(actual, forecast, mask, spike_threshold)
            for name, forecast in forecasts.items()
        },
        "negative_prices": {
            name: extreme_detection(actual, forecast, mask, 0.0, above=False)
            for name, forecast in forecasts.items()
        },
    }
    if dates is not None:
        evaluation["rolling_mae"] = {
            name: rolling_mae(dates, actual, forecast, mask)
            for name, forecast in forecasts.items()
        }
    return evaluation
