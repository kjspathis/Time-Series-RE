"""Figures that explain forecast quality in market terms.

Every figure follows the visualisation guidelines: the form is chosen by
the job of the data, magnitude uses one blue ramp, signed values use the
blue to red diverging pair, and identity uses the fixed categorical
order with at most four line series, each directly labelled. Benchmarks
are drawn in the de-emphasis grey so that models stand out.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsre.data.samples import SampleSet
from tsre.evaluation import style

BENCHMARK_PREFIX = "naive"


def _is_benchmark(name: str) -> bool:
    """Whether a forecast name is a naive benchmark.

    Args:
        name: Forecast name.

    Returns:
        ``True`` for benchmarks.
    """
    return name.startswith(BENCHMARK_PREFIX)


def rank_names(
    evaluation: Mapping[str, Any], metric: str = "mae"
) -> list[str]:
    """Order forecasts from best to worst.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        metric: Metric that defines the order.

    Returns:
        Forecast names, best first.
    """
    summary = evaluation["summary"]
    return sorted(
        summary,
        key=lambda name: np.nan_to_num(summary[name][metric], nan=np.inf),
    )


def leading_names(
    evaluation: Mapping[str, Any], limit: int, reference: str | None = None
) -> list[str]:
    """Select the best forecasts plus the reference benchmark.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        limit: Largest number of names to return.
        reference: Benchmark that is always included.

    Returns:
        Names in ranking order.
    """
    ranked = rank_names(evaluation)
    models = [name for name in ranked if not _is_benchmark(name)]
    chosen = models[: max(limit - 1, 1)] if reference else models[:limit]
    if reference and reference in evaluation["summary"]:
        chosen.append(reference)
    return [name for name in ranked if name in set(chosen)]


def plot_model_ranking(
    evaluation: Mapping[str, Any], path: Path, unit: str, metric: str = "mae"
) -> None:
    """Rank every forecast by one metric.

    Magnitude is the job, so the bars use one blue ramp: the winner in
    the strong step, other models in the soft step and benchmarks in the
    de-emphasis grey. Values are labelled directly, so no axis reading
    is required.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        path: Output image file.
        unit: Price unit.
        metric: Metric to rank by.
    """
    names = rank_names(evaluation, metric)[::-1]
    values = [evaluation["summary"][name][metric] for name in names]
    best = max(
        (value for value in values if np.isfinite(value)), default=np.nan
    )
    colors = []
    for name, value in zip(names, values, strict=True):
        if _is_benchmark(name):
            colors.append(style.DEEMPHASIS)
        elif value == min(values):
            colors.append(style.SEQUENTIAL_STRONG)
        else:
            colors.append(style.SEQUENTIAL_SOFT)
    figure = style.new_figure(8.0, 0.32 * len(names) + 1.4)
    axis = figure.subplots()
    positions = np.arange(len(names))
    axis.barh(positions, values, color=colors, height=0.68, zorder=2)
    axis.set_yticks(positions, names, fontsize=style.FONT_SIZE)
    style.style_axis(
        axis,
        xlabel=f"{metric.upper()} ({unit})",
        grid_axis="x",
    )
    span = best if np.isfinite(best) else 1.0
    for position, value in zip(positions, values, strict=True):
        if np.isfinite(value):
            axis.text(
                value + span * 0.01,
                position,
                f"{value:.2f}",
                va="center",
                fontsize=style.FONT_SIZE,
                color=style.INK_SECONDARY,
            )
    axis.set_xlim(0, span * 1.12)
    style.save(figure, path)


def plot_slot_mae(
    evaluation: Mapping[str, Any],
    path: Path,
    unit: str,
    reference: str | None = None,
) -> None:
    """Show where in the delivery day the error sits.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        path: Output image file.
        unit: Price unit.
        reference: Benchmark drawn in grey for comparison.
    """
    reference = reference or evaluation.get("reference")
    names = leading_names(evaluation, style.MAX_LINE_SERIES, reference)
    figure = style.new_figure(9.0, 4.0)
    axis = figure.subplots()
    hue = 0
    labels = []
    for name in names:
        values = np.asarray(evaluation["slot_mae"][name], dtype=float)
        slots = np.arange(len(values))
        benchmark = _is_benchmark(name)
        color = style.DEEMPHASIS if benchmark else style.CATEGORICAL[hue]
        hue += 0 if benchmark else 1
        axis.plot(slots, values, color=color, linewidth=2.0, zorder=2)
        observed = np.flatnonzero(np.isfinite(values))
        if len(observed):
            labels.append(
                (float(values[observed[-1]]), name, color, observed[-1])
            )
    style.style_axis(
        axis, xlabel="Delivery slot", ylabel=f"MAE ({unit})", grid_axis="y"
    )
    slots_per_day = len(evaluation["slot_mae"][names[0]])
    axis.set_xlim(-0.5, slots_per_day * 1.35)
    style.place_end_labels(axis, labels)
    style.save(figure, path)


def plot_slot_bias(
    evaluation: Mapping[str, Any], model: str, path: Path, unit: str
) -> None:
    """Show systematic over- and under-forecasting per slot.

    Polarity is the job, so the bars use the diverging pair around a
    zero baseline.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        model: Forecast whose bias is drawn.
        path: Output image file.
        unit: Price unit.
    """
    values = np.asarray(evaluation["slot_bias"][model], dtype=float)
    figure = style.new_figure(9.0, 3.4)
    axis = figure.subplots()
    colors = np.where(values >= 0, style.DIVERGING_HIGH, style.DIVERGING_LOW)
    axis.bar(np.arange(len(values)), values, color=colors, width=0.7, zorder=2)
    axis.axhline(0.0, color=style.BASELINE, linewidth=1.0, zorder=1)
    style.style_axis(
        axis,
        title=f"{model}: forecast minus actual",
        xlabel="Delivery slot",
        ylabel=f"Bias ({unit})",
    )
    style.save(figure, path)


def plot_weekday_slot_heatmap(
    evaluation: Mapping[str, Any], model: str, path: Path, unit: str
) -> None:
    """Show the error of every weekday and delivery slot.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        model: Forecast whose errors are drawn.
        path: Output image file.
        unit: Price unit.
    """
    values = np.asarray(evaluation["weekday_slot_mae"][model], dtype=float)
    figure = style.new_figure(9.0, 3.2)
    axis = figure.subplots()
    image = axis.imshow(
        values,
        aspect="auto",
        cmap=style.sequential_colormap(),
        origin="upper",
    )
    axis.set_yticks(
        np.arange(values.shape[0]),
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        fontsize=style.FONT_SIZE,
    )
    style.style_axis(
        axis,
        title=f"{model}: MAE by weekday and slot",
        xlabel="Delivery slot",
        grid_axis="none",
    )
    bar = figure.colorbar(image, ax=axis, pad=0.02)
    bar.set_label(
        f"MAE ({unit})",
        color=style.INK_SECONDARY,
        fontsize=style.FONT_SIZE,
    )
    bar.ax.tick_params(colors=style.INK_MUTED, labelsize=style.FONT_SIZE)
    bar.outline.set_visible(False)
    style.save(figure, path)


def plot_rolling_mae(
    evaluation: Mapping[str, Any],
    path: Path,
    unit: str,
    reference: str | None = None,
) -> None:
    """Show how the error develops over the evaluated period.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts` including
            ``rolling_mae``.
        path: Output image file.
        unit: Price unit.
        reference: Benchmark drawn in grey for comparison.
    """
    if "rolling_mae" not in evaluation:
        return
    reference = reference or evaluation.get("reference")
    names = leading_names(evaluation, style.MAX_LINE_SERIES, reference)
    figure = style.new_figure(9.0, 3.6)
    axis = figure.subplots()
    hue = 0
    for name in names:
        block = evaluation["rolling_mae"][name]
        days = pd.to_datetime(block["first_day"])
        benchmark = _is_benchmark(name)
        color = style.DEEMPHASIS if benchmark else style.CATEGORICAL[hue]
        hue += 0 if benchmark else 1
        axis.plot(
            days,
            block["mae"],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=name,
            zorder=2,
        )
    style.style_axis(
        axis,
        xlabel="First delivery day of the week",
        ylabel=f"MAE ({unit})",
    )
    figure.autofmt_xdate(rotation=0, ha="center")
    style.legend(axis, ncol=min(len(names), 4), loc="upper left")
    style.save(figure, path)


def plot_actual_vs_forecast(
    actual: np.ndarray,
    forecasts: Mapping[str, np.ndarray],
    path: Path,
    unit: str,
) -> None:
    """Compare forecasts with settled prices point by point.

    At most three forecasts are drawn because every pair of colours has
    to stay distinguishable in a scatter plot.

    Args:
        actual: Actual values of shape ``(days, slots)``.
        forecasts: Forecasts by name, best first.
        path: Output image file.
        unit: Price unit.
    """
    chosen = list(forecasts)[: style.MAX_PAIRWISE_SERIES]
    figure = style.new_figure(5.6, 5.4)
    axis = figure.subplots()
    finite = np.isfinite(actual)
    for forecast in forecasts.values():
        finite &= np.isfinite(forecast)
    if not finite.any():
        return
    low = float(np.min(actual[finite]))
    high = float(np.max(actual[finite]))
    axis.plot(
        [low, high],
        [low, high],
        color=style.BASELINE,
        linewidth=1.5,
        zorder=1,
    )
    for number, name in enumerate(chosen):
        axis.scatter(
            actual[finite],
            forecasts[name][finite],
            s=9,
            alpha=0.55,
            linewidths=0,
            color=style.CATEGORICAL[number],
            label=name,
            zorder=2,
        )
    style.style_axis(
        axis,
        xlabel=f"Settled price ({unit})",
        ylabel=f"Forecast ({unit})",
        grid_axis="both",
    )
    style.legend(axis, loc="upper left")
    style.save(figure, path)


def plot_example_days(
    samples: SampleSet,
    forecasts: Mapping[str, np.ndarray],
    model: str,
    path: Path,
    unit: str,
) -> None:
    """Plot the best, median and worst day of a forecaster.

    Args:
        samples: Evaluated samples.
        forecasts: Forecasts by name.
        model: Forecaster whose daily errors choose the days.
        path: Output image file.
        unit: Price unit.
    """
    if len(samples) == 0 or model not in forecasts:
        return
    errors = np.abs(forecasts[model] - samples.target)
    with np.errstate(invalid="ignore"):
        daily = np.nanmean(errors, axis=1)
    valid = np.flatnonzero(np.isfinite(daily))
    if len(valid) == 0:
        return
    ranked = valid[np.argsort(daily[valid])]
    picks = {
        "best day": ranked[0],
        "median day": ranked[len(ranked) // 2],
        "worst day": ranked[-1],
    }
    names = [model] + [
        name for name in forecasts if name != model and _is_benchmark(name)
    ][:1]
    figure = style.new_figure(12.0, 3.6)
    axes = figure.subplots(1, 3, sharey=False)
    slots = np.arange(samples.slots_per_day)
    for axis, (label, row) in zip(axes, picks.items(), strict=True):
        axis.plot(
            slots,
            samples.target[row],
            color=style.INK_PRIMARY,
            linewidth=2.0,
            label="settled price",
            zorder=3,
        )
        for number, name in enumerate(names):
            axis.plot(
                slots,
                forecasts[name][row],
                color=style.DEEMPHASIS
                if _is_benchmark(name)
                else style.CATEGORICAL[number],
                linewidth=2.0,
                label=name,
                zorder=2,
            )
        style.style_axis(
            axis,
            title=f"{label}: {samples.dates[row]} (MAE {daily[row]:.1f})",
            xlabel="Delivery slot",
            ylabel=unit,
        )
    style.legend(axes[0], loc="best")
    style.save(figure, path)


def plot_training_history(
    history: Sequence[Mapping[str, float]], path: Path
) -> None:
    """Plot training and validation losses per epoch.

    Args:
        history: Rows with ``epoch``, ``train_loss`` and ``valid_loss``.
        path: Output image file.
    """
    if not history:
        return
    frame = pd.DataFrame(list(history))
    figure = style.new_figure(7.0, 3.4)
    axis = figure.subplots()
    axis.plot(
        frame["epoch"],
        frame["train_loss"],
        color=style.CATEGORICAL[0],
        linewidth=2.0,
        label="training",
    )
    axis.plot(
        frame["epoch"],
        frame["valid_loss"],
        color=style.CATEGORICAL[1],
        linewidth=2.0,
        label="validation",
    )
    style.style_axis(axis, xlabel="Epoch", ylabel="Loss (scaled target units)")
    style.legend(axis, loc="upper right")
    style.save(figure, path)


def plot_relative_error_facets(
    datasets: Mapping[str, Mapping[str, float]],
    path: Path,
    limit: float = 1.5,
) -> None:
    """Compare relative errors across datasets as small multiples.

    One panel per dataset keeps every bar on the same scale-free axis,
    so markets in different currencies stay comparable. Forecasts far
    above the benchmark are left out because they would compress the
    range where the models actually differ.

    Args:
        datasets: Relative MAE per forecast name, per dataset.
        path: Output image file.
        limit: Largest relative error that is drawn.
    """
    datasets = {
        panel: {
            name: value
            for name, value in values.items()
            if np.isfinite(value) and value <= limit
        }
        for panel, values in datasets.items()
    }
    panels = [name for name, values in datasets.items() if values]
    if not panels:
        return
    height = max(
        0.28 * max(len(values) for values in datasets.values()) + 1.0, 2.5
    )
    figure = style.new_figure(4.6 * len(panels), height)
    axes = figure.subplots(
        1, len(panels), sharex=True, gridspec_kw={"wspace": 0.95}
    )
    axes = np.atleast_1d(axes)
    for axis, panel in zip(axes, panels, strict=True):
        values = datasets[panel]
        names = sorted(values, key=lambda name: values[name], reverse=True)
        scores = [values[name] for name in names]
        colors = [
            style.DEEMPHASIS
            if _is_benchmark(name)
            else (
                style.SEQUENTIAL_STRONG
                if values[name] == min(scores)
                else style.SEQUENTIAL_SOFT
            )
            for name in names
        ]
        positions = np.arange(len(names))
        axis.barh(positions, scores, color=colors, height=0.68, zorder=2)
        axis.set_yticks(positions, names, fontsize=style.FONT_SIZE)
        axis.axvline(1.0, color=style.BASELINE, linewidth=1.0, zorder=1)
        axis.set_xlim(0.0, limit)
        style.style_axis(
            axis,
            title=panel,
            xlabel="MAE relative to the benchmark",
            grid_axis="x",
        )
    style.save(figure, path)
