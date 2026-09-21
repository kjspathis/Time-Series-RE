"""End-to-end commands: quality, train, backtest, predict, pretrain."""

import datetime as dt
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from tsre.config import Config, config_to_dict, load_config, save_config
from tsre.data.loading import (
    load_market_catalog,
    load_pretraining_samples,
    load_task_data,
)
from tsre.data.quality import quality_markdown, quality_report
from tsre.data.samples import SampleSet
from tsre.data.splits import chronological_split, walk_forward_folds
from tsre.errors import ConfigError, ModelError
from tsre.evaluation.backtest import clip_forecast, run_walk_forward
from tsre.evaluation.figures import (
    plot_actual_vs_forecast,
    plot_example_days,
    plot_model_ranking,
    plot_rolling_mae,
    plot_slot_bias,
    plot_slot_mae,
    plot_training_history,
    plot_weekday_slot_heatmap,
)
from tsre.evaluation.metrics import evaluate_forecasts, point_metrics
from tsre.evaluation.reporting import forecast_table, summary_markdown
from tsre.markets import MarketCatalog
from tsre.models.base import ForecastContext, Forecaster
from tsre.models.neural import NeuralForecaster
from tsre.models.registry import (
    create_forecaster,
    forecaster_factory,
    load_forecaster,
    parse_benchmark,
    save_forecaster,
)
from tsre.training.tracking import Tracker
from tsre.utils.log_setup import configure_logging
from tsre.utils.runtime import (
    create_run_directory,
    environment_metadata,
    resolve_device,
    set_seed,
    write_json,
)

logger = logging.getLogger(__name__)


def config_reference_series(config: Config) -> str:
    """Series whose same-day price the auction decision compares with.

    Args:
        config: Experiment configuration.

    Returns:
        Series name, empty when the target has no same-day reference.
    """
    if config.model.residual_to:
        return config.model.residual_to
    for entry in config.backtest.benchmarks:
        name, _, series = entry.partition(":")
        if name == "naive_series" and series:
            return series
    return ""


MODEL_DIRECTORY = "model"
CONFIG_FILE = "config.yaml"


@dataclass
class RunContext:
    """Resources of one command run.

    Attributes:
        config: Experiment configuration.
        run_dir: Directory receiving all artifacts.
        device: PyTorch device.
        tracker: Experiment tracker.
    """

    config: Config
    run_dir: Path
    device: torch.device
    tracker: Tracker


def start_run(config: Config, command: str) -> RunContext:
    """Create the run directory and record reproducibility metadata.

    Args:
        config: Experiment configuration.
        command: Command name used in the directory name.

    Returns:
        The run context.
    """
    set_seed(config.experiment.seed)
    device = resolve_device(config.experiment.device)
    output_dir = config.resolve_path(config.experiment.output_dir)
    label = f"{config.experiment.name}-{config.model.name}-{command}"
    run_dir = create_run_directory(output_dir, label)
    configure_logging(config.experiment.log_level, run_dir / "run.log")
    save_config(config, run_dir / CONFIG_FILE)
    write_json(
        run_dir / "environment.json",
        environment_metadata(
            Path(config.experiment.project_root or Path.cwd())
        ),
    )
    tracker = Tracker(
        config.tracking.wandb, label, run_dir, config_to_dict(config)
    )
    logger.info("Run directory: %s (device %s)", run_dir, device)
    return RunContext(config, run_dir, device, tracker)


def _bounds(
    config: Config, catalog: MarketCatalog
) -> tuple[float, float] | None:
    """Price limits used to clip forecasts.

    Args:
        config: Experiment configuration.
        catalog: Market catalog.

    Returns:
        Price bounds of the target or ``None`` if clipping is disabled.
    """
    if not config.model.clip_to_price_bounds:
        return None
    return catalog.get(config.data.target).price_bounds


def _benchmarks(
    config: Config, context: ForecastContext, probe: SampleSet
) -> dict[str, Any]:
    """Create benchmark factories that apply to the task.

    Args:
        config: Experiment configuration.
        context: Forecaster context.
        probe: Samples used to check that a benchmark applies.

    Returns:
        Benchmark factories by label.
    """
    factories = {}
    for entry in config.backtest.benchmarks:
        if entry == config.model.name:
            continue
        name, params = parse_benchmark(entry)
        factory = forecaster_factory(name, context, params)
        try:
            factory().predict(probe.subset(np.arange(min(1, len(probe)))))
        except ModelError as error:
            logger.warning("Skipping benchmark %s: %s", entry, error)
            continue
        factories[entry] = factory
    return factories


def _fit(
    forecaster: Forecaster, train: SampleSet, valid: SampleSet
) -> dict[str, Any]:
    """Fit a forecaster with or without a separate validation set.

    Args:
        forecaster: Forecaster to fit.
        train: Training samples.
        valid: Validation samples, possibly empty.

    Returns:
        Fit summary.
    """
    if forecaster.uses_validation:
        return forecaster.fit(train, valid if len(valid) else None)
    if len(valid):
        train = SampleSet.concatenate([train, valid])
    return forecaster.fit(train)


def _write_evaluation(
    run: RunContext,
    samples: SampleSet,
    forecasts: dict[str, np.ndarray],
    catalog: MarketCatalog,
    reference: str | None,
    title: str,
    model_label: str,
    write_forecasts: bool = True,
) -> dict[str, Any]:
    """Compute metrics and write tables and figures.

    Args:
        run: Run context.
        samples: Evaluated samples.
        forecasts: Forecasts by label.
        catalog: Market catalog.
        reference: Reference forecast label.
        title: Report title.
        model_label: Label of the main model.
        write_forecasts: Whether the forecast table is written. It is
            skipped when several series share delivery days.

    Returns:
        The evaluation dictionary.
    """
    catalog_target = catalog.get(samples.target_name)
    reference_prices = None
    if config_reference_series(run.config) in samples.future_names:
        column = samples.future_names.index(
            config_reference_series(run.config)
        )
        reference_prices = samples.future[:, :, column].astype(float)
    evaluation = evaluate_forecasts(
        samples.target,
        forecasts,
        samples.weekdays,
        reference,
        samples.dates,
        reference_prices,
    )
    evaluation["target"] = catalog_target.name
    write_json(run.run_dir / "metrics.json", evaluation)
    (run.run_dir / "metrics.md").write_text(
        summary_markdown(evaluation, catalog.unit, title), encoding="utf-8"
    )
    if write_forecasts:
        forecast_table(samples, forecasts, catalog.timezone).to_csv(
            run.run_dir / "forecasts.csv", index=False
        )
    plots = run.run_dir / "plots"
    plot_model_ranking(evaluation, plots / "model_ranking.png", catalog.unit)
    plot_slot_mae(evaluation, plots / "slot_mae.png", catalog.unit)
    plot_slot_bias(
        evaluation, model_label, plots / "slot_bias.png", catalog.unit
    )
    plot_weekday_slot_heatmap(
        evaluation, model_label, plots / "weekday_slot_mae.png", catalog.unit
    )
    plot_rolling_mae(evaluation, plots / "rolling_mae.png", catalog.unit)
    plot_actual_vs_forecast(
        samples.target,
        {model_label: forecasts[model_label]},
        plots / "actual_vs_forecast.png",
        catalog.unit,
    )
    plot_example_days(
        samples,
        forecasts,
        model_label,
        plots / "example_days.png",
        catalog.unit,
    )
    model_metrics = evaluation["summary"].get(model_label, {})
    run.tracker.summary(
        {f"test/{key}": value for key, value in model_metrics.items()}
    )
    logger.info("\n%s", summary_markdown(evaluation, catalog.unit, title))
    return evaluation


def run_quality(config: Config) -> Path:
    """Write a data quality report for the configured task.

    Args:
        config: Experiment configuration.

    Returns:
        The run directory.
    """
    run = start_run(config, "quality")
    task = load_task_data(config)
    samples, build = task.samples(config)
    report = quality_report(task.grid, task.catalog)
    report["samples"] = {
        "candidates": build.candidates,
        "kept": build.kept,
        "dropped": build.dropped,
        "first_day": str(samples.dates.min()) if len(samples) else None,
        "last_day": str(samples.dates.max()) if len(samples) else None,
    }
    write_json(
        run.run_dir / "quality.json", {**report, "preparation": task.report}
    )
    markdown = quality_markdown(report, task.report["source"])
    markdown += (
        f"\nSamples for {config.data.target}: {build.kept} of "
        f"{build.candidates} candidate days kept, "
        f"dropped {build.dropped}.\n"
    )
    (run.run_dir / "quality.md").write_text(markdown, encoding="utf-8")
    logger.info("\n%s", markdown)
    run.tracker.finish()
    return run.run_dir


def run_train(config: Config) -> Path:
    """Fit the configured model on a chronological split and test it.

    Args:
        config: Experiment configuration.

    Returns:
        The run directory.

    Raises:
        ConfigError: If the split leaves no test samples.
    """
    run = start_run(config, "train")
    task = load_task_data(config)
    samples, build = task.samples(config)
    masks = chronological_split(samples.dates, config.split)
    train, valid, test = (
        samples.subset(masks.train),
        samples.subset(masks.valid),
        samples.subset(masks.test),
    )
    write_json(
        run.run_dir / "data_report.json",
        {
            **task.report,
            "samples": {"kept": build.kept, "dropped": build.dropped},
            "split": {
                "train": [
                    str(train.dates.min()),
                    str(train.dates.max()),
                    len(train),
                ],
                "valid": [
                    str(valid.dates.min()),
                    str(valid.dates.max()),
                    len(valid),
                ]
                if len(valid)
                else None,
                "test": [
                    str(test.dates.min()),
                    str(test.dates.max()),
                    len(test),
                ]
                if len(test)
                else None,
            },
        },
    )
    context = ForecastContext(config, task.catalog, run.device, run.tracker)
    model = create_forecaster(
        config.model.name,
        context,
        config.model.params,
        config.model.residual_to,
    )
    summary = _fit(model, train, valid)
    write_json(run.run_dir / "fit_summary.json", summary)
    save_forecaster(
        model,
        config.model.name,
        config.model.params,
        run.run_dir / MODEL_DIRECTORY,
        config.model.residual_to,
    )
    history = getattr(getattr(model, "inner", model), "history", None)
    if history is not None:
        plot_training_history(
            history.epochs,
            run.run_dir / "plots" / "training_history.png",
        )
    if len(test) == 0:
        raise ConfigError("The split has no test samples; adjust 'split'.")
    bounds = _bounds(config, task.catalog)
    forecasts = {config.model.name: clip_forecast(model.predict(test), bounds)}
    for label, factory in _benchmarks(config, context, test).items():
        benchmark = factory()
        _fit(benchmark, train, valid)
        forecasts[label] = clip_forecast(benchmark.predict(test), bounds)
    reference = (
        config.backtest.reference
        if config.backtest.reference in forecasts
        else None
    )
    evaluation = _write_evaluation(
        run,
        test,
        forecasts,
        task.catalog,
        reference,
        f"{config.data.target} test {test.dates.min()} to {test.dates.max()}",
        config.model.name,
    )
    if len(valid):
        valid_forecast = clip_forecast(model.predict(valid), bounds)
        write_json(
            run.run_dir / "validation_metrics.json",
            point_metrics(valid.target, valid_forecast),
        )
    run.tracker.finish()
    logger.info(
        "Test MAE of %s: %.3f %s",
        config.model.name,
        evaluation["summary"][config.model.name]["mae"],
        task.catalog.unit,
    )
    return run.run_dir


def run_backtest(config: Config) -> Path:
    """Evaluate the model and benchmarks with walk-forward refits.

    Args:
        config: Experiment configuration.

    Returns:
        The run directory.
    """
    run = start_run(config, "backtest")
    task = load_task_data(config)
    samples, build = task.samples(config)
    folds = walk_forward_folds(samples.dates, config.backtest)
    context = ForecastContext(config, task.catalog, run.device, run.tracker)
    factories = {
        config.model.name: forecaster_factory(
            config.model.name,
            context,
            config.model.params,
            config.model.residual_to,
        )
    }
    factories.update(_benchmarks(config, context, samples))
    result = run_walk_forward(
        samples, folds, factories, _bounds(config, task.catalog)
    )
    write_json(
        run.run_dir / "backtest_report.json",
        {
            **task.report,
            "samples": {"kept": build.kept, "dropped": build.dropped},
            "folds": result.folds,
        },
    )
    reference = (
        config.backtest.reference
        if config.backtest.reference in factories
        else None
    )
    evaluated = result.samples
    _write_evaluation(
        run,
        evaluated,
        result.forecasts,
        task.catalog,
        reference,
        f"{config.data.target} walk-forward {evaluated.dates.min()} to "
        f"{evaluated.dates.max()}",
        config.model.name,
    )
    run.tracker.finish()
    return run.run_dir


def issuance_deadline(
    catalog: MarketCatalog, target: str, day: dt.date
) -> pd.Timestamp:
    """Local time by which a forecast of a delivery day is due.

    Args:
        catalog: Market catalog.
        target: Target series name.
        day: Delivery day.

    Returns:
        Time zone aware issuance moment.
    """
    issuance = catalog.target(target).issuance
    if issuance is None:
        raise ConfigError(f"'{target}' has no issuance time.")
    wall = pd.Timestamp(day) + pd.Timedelta(minutes=issuance.total_minutes)
    return wall.tz_localize(
        catalog.timezone, ambiguous=True, nonexistent="shift_forward"
    )


def run_predict(
    run_dir: Path,
    day: dt.date,
    output: Path | None = None,
    overrides: list[str] | None = None,
) -> Path:
    """Issue a forecast of one delivery day with a trained model.

    Only data published before the issuance time of the target is used.
    The command fails if any required input is missing instead of
    silently forecasting with incomplete data.

    Args:
        run_dir: Directory of a ``train`` run.
        day: Delivery day to forecast.
        output: CSV destination, inside the run directory if ``None``.
        overrides: Configuration overrides, for example new data files.

    Returns:
        Path of the written forecast.
    """
    config = load_config(run_dir / CONFIG_FILE, overrides or [])
    configure_logging(config.experiment.log_level)
    set_seed(config.experiment.seed)
    device = resolve_device(config.experiment.device)
    task = load_task_data(config, extend_to=day)
    samples, _ = task.samples(
        config, days=[day], require_target=False, strict=True
    )
    context = ForecastContext(config, task.catalog, device)
    model = load_forecaster(run_dir / MODEL_DIRECTORY, context)
    forecast = clip_forecast(
        model.predict(samples), _bounds(config, task.catalog)
    )
    table = forecast_table(
        samples,
        {"forecast": forecast},
        task.catalog.timezone,
        include_actual=False,
    )
    deadline = issuance_deadline(task.catalog, config.data.target, day)
    table.insert(0, "market", config.data.target)
    table["issuance_deadline_local"] = str(deadline)
    table["model"] = config.model.name
    destination = output or (
        run_dir / "forecasts" / f"{config.data.target}_{day.isoformat()}.csv"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    now = pd.Timestamp.now(tz=task.catalog.timezone)
    if now > deadline:
        logger.warning(
            "The issuance deadline %s has passed; "
            "this forecast is a backfill.",
            deadline,
        )
    logger.info("Wrote %d slots to %s", len(table), destination)
    return destination


def run_pretrain(config: Config) -> Path:
    """Fit a forecaster on UTSD series and score held-out blocks.

    Neural forecasters are saved so that ``model.init_from`` can
    initialise a market model from them. Other forecasters are only
    evaluated, which makes the command a generic benchmark of every
    model on the same corpus.

    Args:
        config: Experiment configuration with the UTSD source.

    Returns:
        The run directory.
    """
    run = start_run(config, "pretrain")
    train, valid, _, report = load_pretraining_samples(config)
    write_json(run.run_dir / "data_report.json", report)
    catalog = load_market_catalog(config)
    context = ForecastContext(config, catalog, run.device, run.tracker)
    model = create_forecaster(config.model.name, context, config.model.params)
    summary = _fit(model, train, valid)
    save_forecaster(
        model,
        config.model.name,
        config.model.params,
        run.run_dir / MODEL_DIRECTORY,
    )
    if isinstance(model, NeuralForecaster):
        plot_training_history(
            model.history.epochs,
            run.run_dir / "plots" / "training_history.png",
        )
    if len(valid) == 0:
        run.tracker.finish()
        return run.run_dir
    forecasts = {config.model.name: model.predict(valid)}
    for label, factory in _benchmarks(config, context, valid).items():
        benchmark = factory()
        _fit(benchmark, train, valid.subset(np.zeros(0, dtype=int)))
        forecasts[label] = benchmark.predict(valid)
    reference = (
        config.backtest.reference
        if config.backtest.reference in forecasts
        else None
    )
    evaluation = _write_evaluation(
        run,
        valid,
        forecasts,
        catalog,
        reference,
        f"{config.experiment.name} held-out blocks",
        config.model.name,
        write_forecasts=False,
    )
    write_json(
        run.run_dir / "fit_summary.json",
        {**summary, "validation": evaluation["summary"][config.model.name]},
    )
    run.tracker.finish()
    return run.run_dir
