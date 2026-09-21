"""Assemble grids and samples for a configured forecasting task."""

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tsre.config import Config
from tsre.data.samples import (
    BuildReport,
    FeaturePlan,
    SampleSet,
    build_samples,
    make_feature_plan,
)
from tsre.data.sources.nyiso import load_nyiso_frames
from tsre.data.sources.rener import load_rener_frames
from tsre.data.sources.utsd import SERIES_NAME, load_utsd_series
from tsre.errors import ConfigError, DataError
from tsre.markets import MarketCatalog, load_catalog
from tsre.timegrid import DailyGrid, build_grid

logger = logging.getLogger(__name__)


@dataclass
class TaskData:
    """Everything needed to build samples of one target market.

    Attributes:
        catalog: Market catalog.
        plan: Feature plan of the target.
        grid: Grid with every series of the plan.
        report: Source and grid preparation report.
    """

    catalog: MarketCatalog
    plan: FeaturePlan
    grid: DailyGrid
    report: dict[str, Any] = field(default_factory=dict)

    def samples(
        self,
        config: Config,
        days: list[dt.date] | None = None,
        require_target: bool = True,
        strict: bool = False,
    ) -> tuple[SampleSet, BuildReport]:
        """Build samples with the configured missing data thresholds.

        Args:
            config: Experiment configuration.
            days: Delivery days to build, all if ``None``.
            require_target: Whether days need settled target values.
            strict: Raise on unavailable inputs instead of dropping.

        Returns:
            Samples and build report.
        """
        return build_samples(
            self.grid,
            self.plan,
            config.data.missing,
            days=days,
            require_target=require_target,
            strict=strict,
        )


def load_market_catalog(config: Config) -> MarketCatalog:
    """Load the market catalog referenced by a configuration.

    Args:
        config: Experiment configuration.

    Returns:
        The market catalog.
    """
    return load_catalog(
        config.resolve_path(config.data.markets_file),
        Path(config.experiment.project_root or Path.cwd()),
    )


def feature_plan(config: Config, catalog: MarketCatalog) -> FeaturePlan:
    """Build the feature plan of a configuration.

    Args:
        config: Experiment configuration.
        catalog: Market catalog.

    Returns:
        The feature plan.
    """
    data = config.data
    return make_feature_plan(
        catalog,
        data.target,
        data.inputs,
        data.calendar_features,
        data.holiday_calendar,
        data.resolution_minutes,
        data.lookback_days,
    )


def load_task_data(
    config: Config, extend_to: dt.date | None = None
) -> TaskData:
    """Load market data and arrange it on the delivery day grid.

    Args:
        config: Experiment configuration with a market data source.
        extend_to: Optional last delivery day to pad the grid to, used
            to forecast days after the last data point.

    Returns:
        The task data.

    Raises:
        ConfigError: If the source does not provide market data.
        DataError: If configured series are missing from the data.
    """
    catalog = load_market_catalog(config)
    plan = feature_plan(config, catalog)
    data = config.data
    if data.source == "rener" and data.rener is not None:
        frames, source_report = load_rener_frames(
            data.rener, catalog.timezone, config.resolve_path
        )
    elif data.source == "nyiso" and data.nyiso is not None:
        frames, source_report = load_nyiso_frames(
            data.nyiso, config.resolve_path
        )
    else:
        raise ConfigError(
            f"Source '{data.source}' does not provide market data; use "
            "the pretrain command for UTSD."
        )
    first = dt.date.fromisoformat(data.start_date) if data.start_date else None
    last = dt.date.fromisoformat(data.end_date) if data.end_date else None
    grid, grid_report = build_grid(
        frames, data.resolution_minutes, catalog.timezone, first, last
    )
    missing = [name for name in plan.series if name not in grid.series]
    if missing:
        raise DataError(
            f"Series {missing} are configured but not provided by the "
            f"'{data.source}' source. Provided: {grid.series}."
        )
    grid = grid.select(plan.series)
    if extend_to is not None:
        grid = grid.extend_to(extend_to)
    report = {
        "source": source_report,
        "grid": {
            "first_day": str(grid.start),
            "last_day": str(grid.end),
            "days": grid.n_days,
            "frames": grid_report.frames,
            "dst_interpolated_slots": grid_report.dst_interpolated,
            "missing_share": {
                name: grid_report.missing_share.get(name)
                for name in plan.series
            },
        },
        "plan": plan.describe(),
    }
    logger.info(
        "Grid %s..%s with %d days at %d minutes; availability lags %s",
        grid.start,
        grid.end,
        grid.n_days,
        grid.resolution_minutes,
        plan.lags,
    )
    return TaskData(catalog=catalog, plan=plan, grid=grid, report=report)


def load_pretraining_samples(
    config: Config,
) -> tuple[SampleSet, SampleSet, FeaturePlan, dict[str, Any]]:
    """Build training and validation samples from UTSD series.

    Args:
        config: Experiment configuration with the UTSD source.

    Returns:
        Training samples, validation samples, feature plan and report.

    Raises:
        ConfigError: If the configuration does not use UTSD.
        DataError: If no samples can be built.
    """
    data = config.data
    if data.source != "utsd" or data.utsd is None:
        raise ConfigError("Pretraining requires 'data.source: utsd'.")
    if data.target != SERIES_NAME or data.inputs not in ([], [SERIES_NAME]):
        raise ConfigError(
            f"UTSD provides a single series named '{SERIES_NAME}'; set "
            f"'data.target: {SERIES_NAME}' and no other inputs."
        )
    if data.calendar_features:
        raise ConfigError(
            "UTSD series have no calendar; clear calendar features."
        )
    catalog = load_market_catalog(config)
    plan = feature_plan(config, catalog)
    if 1440 // data.resolution_minutes != data.utsd.block_length:
        raise ConfigError(
            "'data.resolution_minutes' must equal "
            "1440 / 'data.utsd.block_length'."
        )
    series, report = load_utsd_series(
        data.utsd, config.resolve_path, data.lookback_days + 2
    )
    train_parts, valid_parts = [], []
    for number, item in enumerate(series):
        samples, _ = build_samples(item.grid, plan, data.missing, group=number)
        if len(samples) == 0:
            continue
        first_valid = np.datetime64(
            item.grid.start + dt.timedelta(days=item.train_blocks), "D"
        )
        train_parts.append(samples.subset(samples.dates < first_valid))
        valid_parts.append(samples.subset(samples.dates >= first_valid))
    train_parts = [part for part in train_parts if len(part)]
    valid_parts = [part for part in valid_parts if len(part)]
    if not train_parts:
        raise DataError("No UTSD training samples could be built.")
    train = SampleSet.concatenate(train_parts)
    valid = (
        SampleSet.concatenate(valid_parts)
        if valid_parts
        else train.subset(np.zeros(0, dtype=int))
    )
    report.update({"train_samples": len(train), "valid_samples": len(valid)})
    return train, valid, plan, report
