"""UTSD pretraining corpus from the Hugging Face Hub.

UTSD is a large collection of univariate series from many domains that
is used here to pretrain neural forecasters before fine-tuning them on
market data. Each series is standardised with statistics of its
training part and cut into blocks of ``block_length`` steps, which play
the role of delivery days so that the regular sample builder and models
can be reused unchanged.
"""

import datetime as dt
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tsre.config import UTSDSourceConfig
from tsre.errors import ConfigError, DataError, DependencyError
from tsre.timegrid import MINUTES_PER_DAY, DailyGrid

logger = logging.getLogger(__name__)

SERIES_NAME = "value"
GRID_START = dt.date(2000, 1, 1)
EPSILON = 1e-8


@dataclass
class UTSDSeries:
    """One standardised UTSD series arranged in blocks.

    Attributes:
        item_id: Identifier of the series in UTSD.
        grid: Blocks of the series as a grid with one series.
        train_blocks: Number of leading blocks used for training.
    """

    item_id: str
    grid: DailyGrid
    train_blocks: int


def shard_filename(subset: str, shard: int, total: int) -> str:
    """Name of a UTSD Arrow shard inside the dataset repository.

    Args:
        subset: UTSD configuration name.
        shard: Zero based shard index.
        total: Number of shards of the subset.

    Returns:
        Repository relative file name.
    """
    return f"{subset}/data-{shard:05d}-of-{total:05d}.arrow"


def _shard_count(repo_id: str, subset: str) -> int:
    """Count the Arrow shards of a UTSD subset.

    Args:
        repo_id: Dataset repository.
        subset: UTSD configuration name.

    Returns:
        Number of shards.

    Raises:
        DataError: If the subset has no shards.
    """
    from huggingface_hub import list_repo_files

    files = [
        name
        for name in list_repo_files(repo_id, repo_type="dataset")
        if name.startswith(f"{subset}/") and name.endswith(".arrow")
    ]
    if not files:
        raise DataError(f"No Arrow shards found for {repo_id}/{subset}.")
    return len(files)


def blocks_from_values(
    item_id: str,
    values: np.ndarray,
    block_length: int,
    valid_fraction: float,
    max_blocks: int | None = None,
) -> UTSDSeries:
    """Standardise a series and cut it into blocks.

    Leading steps that do not fill a whole block are discarded so that
    the last block ends with the last observation.

    Args:
        item_id: Series identifier.
        values: One dimensional series.
        block_length: Steps per block.
        valid_fraction: Trailing share of blocks reserved for
            validation.
        max_blocks: Keep only the most recent blocks.

    Returns:
        The blocked series.

    Raises:
        ConfigError: If ``block_length`` does not divide a day.
    """
    if MINUTES_PER_DAY % block_length:
        raise ConfigError("'block_length' must divide 1440 (24, 48, 96).")
    usable = len(values) - len(values) % block_length
    if max_blocks is not None:
        usable = min(usable, max_blocks * block_length)
    trimmed = np.asarray(values[len(values) - usable :], dtype=float)
    n_blocks = usable // block_length
    train_blocks = max(1, int(round(n_blocks * (1.0 - valid_fraction))))
    reference = trimmed[: train_blocks * block_length]
    center = float(np.nanmean(reference))
    scale = float(np.nanstd(reference))
    scaled = (trimmed - center) / (scale if scale > EPSILON else 1.0)
    grid = DailyGrid(
        start=GRID_START,
        values=scaled.reshape(n_blocks, block_length, 1),
        series=[SERIES_NAME],
        resolution_minutes=MINUTES_PER_DAY // block_length,
        timezone="UTC",
    )
    return UTSDSeries(item_id=item_id, grid=grid, train_blocks=train_blocks)


def load_utsd_series(
    settings: UTSDSourceConfig,
    resolve: Callable[[str], Path],
    minimum_blocks: int,
) -> tuple[list[UTSDSeries], dict[str, Any]]:
    """Download UTSD shards and convert the selected series.

    Args:
        settings: Source settings.
        resolve: Function resolving configuration paths.
        minimum_blocks: Minimum number of blocks per series, at least
            the lookback plus a few target days.

    Returns:
        Blocked series and a report.

    Raises:
        DependencyError: If ``datasets`` or ``huggingface_hub`` are not
            installed.
        DataError: If no series matches the filters.
    """
    try:
        import datasets
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise DependencyError(
            "UTSD requires the 'hf' extra: pip install 'tsre[hf]'."
        ) from error
    cache_dir = resolve(settings.cache_dir)
    total = _shard_count(settings.repo_id, settings.subset)
    needed = max(settings.min_blocks, minimum_blocks) * settings.block_length
    prefixes = tuple(settings.item_id_prefixes)
    series: list[UTSDSeries] = []
    skipped_short = 0
    for shard in settings.shards:
        if not 0 <= shard < total:
            raise ConfigError(f"UTSD shard {shard} outside 0..{total - 1}.")
        path = hf_hub_download(
            settings.repo_id,
            shard_filename(settings.subset, shard, total),
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        table = datasets.Dataset.from_file(path)
        for record in table:
            item_id = str(record["item_id"])
            if prefixes and not item_id.startswith(prefixes):
                continue
            values = np.asarray(record["target"], dtype=float).reshape(-1)
            if len(values) < needed or np.isnan(values).all():
                skipped_short += 1
                continue
            series.append(
                blocks_from_values(
                    item_id,
                    values,
                    settings.block_length,
                    settings.valid_fraction,
                    settings.max_blocks,
                )
            )
            if settings.max_series and len(series) >= settings.max_series:
                break
        if settings.max_series and len(series) >= settings.max_series:
            break
    if not series:
        raise DataError("No UTSD series matched the configured filters.")
    report = {
        "shards": list(settings.shards),
        "series": len(series),
        "skipped_short_series": skipped_short,
        "blocks": int(sum(item.grid.n_days for item in series)),
    }
    logger.info("Loaded %d UTSD series", len(series))
    return series, report
