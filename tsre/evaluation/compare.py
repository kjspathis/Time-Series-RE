"""Compare the forecasts of several runs on common delivery slots."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from tsre.errors import ConfigError, DataError
from tsre.evaluation.figures import (
    plot_model_ranking,
    plot_rolling_mae,
    plot_slot_bias,
    plot_slot_mae,
    plot_weekday_slot_heatmap,
)
from tsre.evaluation.metrics import diebold_mariano, evaluate_forecasts
from tsre.markets import load_catalog

KEYS = ["delivery_day", "slot"]
BASE_COLUMNS = {*KEYS, "timestamp_local", "timestamp_utc", "actual"}


def _run_settings(run_dir: Path) -> tuple[str, str, str]:
    """Read the target, model and experiment names of a run.

    Args:
        run_dir: Run directory with ``config.yaml``.

    Returns:
        Target series, model name and experiment name.

    Raises:
        DataError: If the run has no configuration or forecasts.
    """
    config = _run_config(run_dir)
    return (
        str(config.data.target),
        str(config.model.name),
        str(config.experiment.name),
    )


def _run_config(run_dir: Path) -> Any:
    """Load the configuration stored with a run.

    Args:
        run_dir: Run directory with ``config.yaml``.

    Returns:
        The configuration document.

    Raises:
        DataError: If the run has no configuration or forecasts.
    """
    config_path = run_dir / "config.yaml"
    if not config_path.is_file() or not (run_dir / "forecasts.csv").is_file():
        raise DataError(f"{run_dir} is not a train or backtest run.")
    return OmegaConf.load(config_path)


def price_unit(run_dir: Path) -> str:
    """Price unit of the market a run forecasts.

    Args:
        run_dir: Run directory.

    Returns:
        Unit of the market catalog, empty when it cannot be read.
    """
    config = _run_config(run_dir)
    root = Path(str(config.experiment.project_root or Path.cwd()))
    catalog_path = Path(str(config.data.markets_file))
    if not catalog_path.is_absolute():
        catalog_path = root / catalog_path
    try:
        return load_catalog(catalog_path, root).unit
    except ConfigError:
        return ""


def merge_runs(runs: Sequence[tuple[str | None, Path]]) -> pd.DataFrame:
    """Merge the forecast tables of several runs.

    The main model of each run is renamed to its label, benchmark
    columns are kept once.

    Args:
        runs: Optional labels with run directories. Runs without a
            label are named ``<experiment>-<model>``.

    Returns:
        Table indexed by delivery day and slot with the actual value
        and one column per forecast.

    Raises:
        DataError: If runs forecast different targets or labels clash.
    """
    merged: pd.DataFrame | None = None
    targets = set()
    for label, run_dir in runs:
        target, model, experiment = _run_settings(run_dir)
        targets.add(target)
        name = label or f"{experiment}-{model}"
        table = pd.read_csv(run_dir / "forecasts.csv")
        table = table.drop_duplicates(KEYS).set_index(KEYS)
        columns = [c for c in table.columns if c not in BASE_COLUMNS]
        renamed = table[columns].rename(columns={model: name})
        if merged is None:
            merged = table[["actual"]].join(renamed, how="outer")
            continue
        if name in merged.columns:
            raise DataError(f"Duplicate run label '{name}'; use LABEL=PATH.")
        new = [c for c in renamed.columns if c not in merged.columns]
        merged = merged.join(renamed[new], how="outer")
    if merged is None:
        raise DataError("No runs to compare.")
    if len(targets) > 1:
        raise DataError(f"Runs forecast different targets: {sorted(targets)}.")
    return merged.sort_index()


def compare_runs(
    runs: Sequence[tuple[str | None, Path]], reference: str | None
) -> dict[str, Any]:
    """Evaluate the forecasts of several runs on common slots.

    Args:
        runs: Optional labels with run directories.
        reference: Forecast used for relative MAE and tests.

    Returns:
        Evaluation with an additional Diebold-Mariano p-value of the
        best forecast against every other forecast.

    Raises:
        DataError: If the reference forecast is not available.
    """
    merged = merge_runs(runs)
    days = merged.index.get_level_values("delivery_day").unique().sort_values()
    slots = int(merged.index.get_level_values("slot").max()) + 1
    rows = merged.index.get_level_values("delivery_day").map(
        {day: number for number, day in enumerate(days)}
    )
    columns = merged.index.get_level_values("slot").to_numpy()

    def as_array(name: str) -> np.ndarray:
        """Arrange one column as a day by slot array."""
        values = np.full((len(days), slots), np.nan)
        values[rows.to_numpy(), columns] = merged[name].to_numpy()
        return values

    names = [name for name in merged.columns if name != "actual"]
    if reference is not None and reference not in names:
        raise DataError(f"Reference '{reference}' not found in {names}.")
    actual = as_array("actual")
    forecasts = {name: as_array(name) for name in names}
    weekdays = pd.DatetimeIndex(days).dayofweek.to_numpy()
    same_day = [name for name in names if name.startswith("naive_series:")]
    reference_prices = as_array(same_day[0]) if same_day else None
    evaluation = evaluate_forecasts(
        actual,
        forecasts,
        weekdays,
        reference,
        np.asarray(days),
        reference_prices,
    )
    evaluation["same_day_reference"] = same_day[0] if same_day else None
    summary = evaluation["summary"]
    best = min(
        names,
        key=lambda name: np.nan_to_num(summary[name]["mae"], nan=math.inf),
    )
    mask = np.isfinite(actual)
    for forecast in forecasts.values():
        mask &= np.isfinite(forecast)
    for name in names:
        if name != best:
            test = diebold_mariano(
                actual, forecasts[best], forecasts[name], mask
            )
            summary[name]["dm_best_better_p_value"] = test["p_value"]
    evaluation["best"] = best
    evaluation["first_day"] = str(days[0])
    evaluation["last_day"] = str(days[-1])
    return evaluation


def write_figures(
    evaluation: dict[str, Any], directory: Path, unit: str
) -> list[str]:
    """Render the figure set of a comparison.

    Args:
        evaluation: Output of :func:`compare_runs`.
        directory: Directory receiving the images.
        unit: Price unit.

    Returns:
        File names of the written images.
    """
    best = evaluation["best"]
    plot_model_ranking(evaluation, directory / "model_ranking.png", unit)
    plot_slot_mae(evaluation, directory / "slot_mae.png", unit)
    plot_slot_bias(evaluation, best, directory / "slot_bias.png", unit)
    plot_weekday_slot_heatmap(
        evaluation, best, directory / "weekday_slot_mae.png", unit
    )
    plot_rolling_mae(evaluation, directory / "rolling_mae.png", unit)
    return [
        "model_ranking.png",
        "slot_mae.png",
        "rolling_mae.png",
        "slot_bias.png",
        "weekday_slot_mae.png",
    ]


def comparison_markdown(evaluation: dict[str, Any], title: str) -> str:
    """Render a comparison as a ranked Markdown table.

    Args:
        evaluation: Output of :func:`compare_runs`.
        title: Heading of the table.

    Returns:
        Markdown text.
    """

    def number(value: Any, digits: int) -> str:
        """Format a metric, leaving missing values empty."""
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return f"{value:.{digits}f}"

    lines = [
        f"## {title}",
        "",
        f"{evaluation['first_day']} to {evaluation['last_day']}, "
        f"{evaluation['evaluated_days']} days, "
        f"{evaluation['evaluated_slots']} slots, reference "
        f"{evaluation['reference']}, best {evaluation['best']}.",
        "",
        "| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | "
        "DM p vs reference | DM p best better |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(
        evaluation["summary"].items(),
        key=lambda item: np.nan_to_num(item[1]["mae"], nan=math.inf),
    )
    for rank, (name, metrics) in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {name} | {number(metrics['mae'], 2)} | "
            f"{number(metrics['rmse'], 2)} | {number(metrics['smape'], 2)} | "
            f"{number(metrics.get('rmae'), 3)} | "
            f"{number(metrics.get('dm_p_value'), 3)} | "
            f"{number(metrics.get('dm_best_better_p_value'), 3)} |"
        )
    return "\n".join(lines) + "\n"
