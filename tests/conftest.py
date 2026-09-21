"""Shared fixtures that build synthetic markets, grids and configs."""

import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from tsre.config import Config, config_from_dict
from tsre.markets import DayOffset, MarketCatalog, SeriesSpec
from tsre.models.base import ForecastContext
from tsre.timegrid import DailyGrid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
START = dt.date(2024, 1, 1)


def make_catalog(timezone: str = "UTC") -> MarketCatalog:
    """Build a catalog with the Greek auction timing rules.

    Args:
        timezone: Time zone of the catalog.

    Returns:
        Market catalog with DAM, IDA1, IDA2, IDA3 and exogenous series.
    """
    series = {
        "DAM": SeriesSpec(
            "DAM",
            "market",
            DayOffset.parse("D-1 13:00"),
            DayOffset.parse("D-1 11:00"),
            price_bounds=(-500.0, 4000.0),
        ),
        "IDA1": SeriesSpec(
            "IDA1",
            "market",
            DayOffset.parse("D-1 15:30"),
            DayOffset.parse("D-1 14:00"),
            price_bounds=(-9999.0, 9999.0),
        ),
        "IDA2": SeriesSpec(
            "IDA2",
            "market",
            DayOffset.parse("D-1 22:30"),
            DayOffset.parse("D-1 21:00"),
        ),
        "IDA3": SeriesSpec(
            "IDA3",
            "market",
            DayOffset.parse("D 10:30"),
            DayOffset.parse("D 09:00"),
            delivery_start_minute=12 * 60,
        ),
        "res": SeriesSpec("res", "exogenous", DayOffset.parse("D-1 10:00")),
        "balancing": SeriesSpec(
            "balancing", "exogenous", DayOffset.parse("D+1 01:00")
        ),
    }
    return MarketCatalog(timezone=timezone, unit="EUR/MWh", series=series)


def synthetic_prices(
    n_days: int, resolution: int, seed: int = 0
) -> dict[str, np.ndarray]:
    """Generate price-like series with daily and weekly seasonality.

    Args:
        n_days: Number of days.
        resolution: Slot length in minutes.
        seed: Random seed.

    Returns:
        Arrays of shape ``(days, slots)`` by series name.
    """
    rng = np.random.default_rng(seed)
    slots = 1440 // resolution
    slot_angle = 2 * np.pi * np.arange(slots) / slots
    day_angle = 2 * np.pi * np.arange(n_days) / 7
    level = (
        100
        + 15 * np.sin(day_angle)[:, None]
        + 25 * np.sin(slot_angle)[None, :]
    )
    res = (
        3000
        + 800 * np.cos(slot_angle)[None, :]
        + rng.normal(0, 50, (n_days, slots))
    )
    dam = level - 0.01 * (res - 3000) + rng.normal(0, 3, (n_days, slots))
    ida1 = dam + rng.normal(0, 2, (n_days, slots))
    ida2 = ida1 + rng.normal(0, 2, (n_days, slots))
    ida3 = ida2 + rng.normal(0, 2, (n_days, slots))
    ida3[:, : slots // 2] = np.nan
    balancing = dam + rng.normal(0, 10, (n_days, slots))
    return {
        "DAM": dam,
        "IDA1": ida1,
        "IDA2": ida2,
        "IDA3": ida3,
        "res": res,
        "balancing": balancing,
    }


def make_grid(
    n_days: int = 90,
    resolution: int = 60,
    names: tuple[str, ...] = (
        "DAM",
        "IDA1",
        "IDA2",
        "IDA3",
        "res",
        "balancing",
    ),
    seed: int = 0,
) -> DailyGrid:
    """Build a synthetic grid.

    Args:
        n_days: Number of days.
        resolution: Slot length in minutes.
        names: Series to include.
        seed: Random seed.

    Returns:
        The grid starting on :data:`START`.
    """
    prices = synthetic_prices(n_days, resolution, seed)
    values = np.stack([prices[name] for name in names], axis=-1)
    return DailyGrid(START, values, list(names), resolution, "UTC")


def write_market_files(
    directory: Path, n_days: int = 90, resolution: int = 60, seed: int = 0
) -> tuple[Path, Path]:
    """Write synthetic price and exogenous CSV files.

    Args:
        directory: Target directory.
        n_days: Number of days.
        resolution: Native resolution of the files in minutes.
        seed: Random seed.

    Returns:
        Paths of the price file and the exogenous file.
    """
    prices = synthetic_prices(n_days, resolution, seed)
    slots = 1440 // resolution
    stamps = pd.date_range(
        START, periods=n_days * slots, freq=f"{resolution}min"
    )
    price_frame = pd.DataFrame(
        {
            "DateTime": stamps,
            **{
                name: prices[name].reshape(-1)
                for name in ("DAM", "IDA1", "IDA2", "IDA3")
            },
        }
    )
    exogenous = pd.DataFrame(
        {
            "STARTDATE": stamps,
            "RES Forecast (MW)": prices["res"].reshape(-1),
            "Balancing": prices["balancing"].reshape(-1),
        }
    )
    price_path = directory / "prices.csv"
    exogenous_path = directory / "exogenous.csv"
    price_frame.to_csv(price_path, index=False)
    exogenous.to_csv(exogenous_path, index=False)
    return price_path, exogenous_path


CATALOG_YAML = """
timezone: UTC
unit: EUR/MWh
series:
  DAM: {kind: market, issuance: "D-1 11:00", publication: "D-1 13:00",
        price_bounds: [-500.0, 4000.0]}
  IDA1: {kind: market, issuance: "D-1 14:00", publication: "D-1 15:30",
         price_bounds: [-9999.0, 9999.0]}
  IDA2: {kind: market, issuance: "D-1 21:00", publication: "D-1 22:30"}
  IDA3: {kind: market, issuance: "D 09:00", publication: "D 10:30",
         delivery_start: "12:00"}
  res: {kind: exogenous, publication: "D-1 10:00"}
  balancing: {kind: exogenous, publication: "D+1 01:00"}
"""


def base_config_dict(directory: Path, **data_overrides: Any) -> dict[str, Any]:
    """Configuration mapping for synthetic end-to-end runs.

    Args:
        directory: Temporary project directory.
        **data_overrides: Values replacing keys of the data section.

    Returns:
        Configuration mapping.
    """
    price_path, exogenous_path = write_market_files(directory)
    catalog_path = directory / "markets.yaml"
    catalog_path.write_text(CATALOG_YAML, encoding="utf-8")
    data = {
        "source": "rener",
        "markets_file": str(catalog_path),
        "target": "DAM",
        "inputs": ["DAM", "IDA1", "res", "balancing"],
        "calendar_features": ["slot", "day_of_week"],
        "resolution_minutes": 60,
        "lookback_days": 7,
        "rener": {
            "cache_dir": None,
            "files": [
                {
                    "path": str(price_path),
                    "timestamp_column": "DateTime",
                    "columns": {
                        "DAM": "DAM",
                        "IDA1": "IDA1",
                        "IDA2": "IDA2",
                        "IDA3": "IDA3",
                    },
                },
                {
                    "path": str(exogenous_path),
                    "timestamp_column": "STARTDATE",
                    "columns": {
                        "RES Forecast (MW)": "res",
                        "Balancing": "balancing",
                    },
                },
            ],
        },
    }
    data.update(data_overrides)
    return {
        "experiment": {
            "name": "synthetic",
            "seed": 7,
            "output_dir": str(directory / "runs"),
            "project_root": str(directory),
            "log_level": "WARNING",
        },
        "data": data,
        "split": {
            "train_end": "2024-02-29",
            "valid_end": "2024-03-10",
            "test_end": "2024-03-30",
        },
        "model": {"name": "lear"},
        "train": {
            "epochs": 3,
            "batch_size": 16,
            "log_every_epochs": 1,
            "early_stopping": {"patience": 2},
        },
        "backtest": {
            "test_start": "2024-03-11",
            "test_end": "2024-03-30",
            "refit_every_days": 10,
            "validation_days": 10,
            "benchmarks": ["naive_similar_day", "naive_d1"],
            "reference": "naive_similar_day",
        },
    }


@pytest.fixture
def catalog() -> MarketCatalog:
    """Catalog with the Greek auction timing rules."""
    return make_catalog()


@pytest.fixture
def config_factory(tmp_path: Path) -> Callable[..., Config]:
    """Factory of validated synthetic configurations."""

    def factory(**data_overrides: Any) -> Config:
        """Build a configuration with optional data overrides."""
        return config_from_dict(base_config_dict(tmp_path, **data_overrides))

    return factory


@pytest.fixture
def context(
    config_factory: Callable[..., Config], catalog: MarketCatalog
) -> ForecastContext:
    """Forecaster context on the CPU."""
    return ForecastContext(config_factory(), catalog, torch.device("cpu"))
