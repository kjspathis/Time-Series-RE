"""Tables and Markdown summaries of forecast results."""

import datetime as dt
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from tsre.data.samples import SampleSet
from tsre.timegrid import slot_timestamps


def forecast_table(
    samples: SampleSet,
    forecasts: Mapping[str, np.ndarray],
    timezone: str,
    include_actual: bool = True,
) -> pd.DataFrame:
    """Long table of forecasts with real timestamps.

    Skipped DST slots are omitted and repeated slots appear twice with
    the same values.

    Args:
        samples: Forecast samples.
        forecasts: Forecasts by name aligned with ``samples``.
        timezone: Market time zone.
        include_actual: Whether to add the actual target values.

    Returns:
        Table with delivery day, slot, local and UTC timestamps, the
        actual value and one column per forecast, restricted to the
        target delivery window.
    """
    frames = []
    window = np.flatnonzero(samples.target_window)
    for row, day in enumerate(samples.dates.astype(dt.date)):
        stamps = slot_timestamps(day, samples.resolution_minutes, timezone)
        stamps = stamps[stamps["slot"].isin(window)].copy()
        stamps.insert(0, "delivery_day", str(day))
        slots = stamps["slot"].to_numpy()
        if include_actual:
            stamps["actual"] = samples.target[row, slots]
        for name, forecast in forecasts.items():
            stamps[name] = forecast[row, slots]
        frames.append(stamps)
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    table["timestamp_local"] = table["timestamp_local"].astype(str)
    table["timestamp_utc"] = table["timestamp_utc"].astype(str)
    return table


def summary_markdown(evaluation: dict[str, Any], unit: str, title: str) -> str:
    """Render the metric summary as a Markdown table.

    Args:
        evaluation: Output of
            :func:`tsre.evaluation.metrics.evaluate_forecasts`.
        unit: Price unit.
        title: Heading of the table.

    Returns:
        Markdown text.
    """
    rows = sorted(
        evaluation["summary"].items(),
        key=lambda item: np.nan_to_num(item[1]["mae"], nan=np.inf),
    )
    lines = [
        f"## {title}",
        "",
        f"Evaluated days: {evaluation['evaluated_days']}, slots: "
        f"{evaluation['evaluated_slots']}, "
        f"reference: {evaluation['reference']}.",
        "",
        f"| Forecaster | MAE ({unit}) | RMSE ({unit}) | sMAPE (%) | "
        "rMAE | DM p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in rows:
        p_value = metrics.get("dm_p_value")
        rmae = metrics.get("rmae")
        rmae_text = "" if rmae is None else f"{rmae:.3f}"
        p_value_text = (
            "" if p_value is None or np.isnan(p_value) else f"{p_value:.3f}"
        )
        lines.append(
            f"| {name} | {metrics['mae']:.2f} | {metrics['rmse']:.2f} | "
            f"{metrics['smape']:.2f} | {rmae_text} | {p_value_text} |"
        )
    return "\n".join(lines) + "\n"
