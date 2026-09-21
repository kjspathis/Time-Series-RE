"""Spreadsheet and CSV loading shared by file based sources."""

import hashlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from tsre.config import FileSourceConfig
from tsre.errors import DataError

logger = logging.getLogger(__name__)

CACHE_VERSION = "1"


def _cache_key(path: Path, spec: FileSourceConfig) -> str:
    """Build a cache key that changes whenever the file or spec changes.

    Args:
        path: Resolved file path.
        spec: File description.

    Returns:
        Hexadecimal digest.
    """
    stat = path.stat()
    parts = [
        CACHE_VERSION,
        str(path),
        str(stat.st_size),
        str(stat.st_mtime_ns),
        str(spec.sheet),
        spec.timestamp_column,
        repr(sorted(spec.columns.items())),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _read_raw(path: Path, spec: FileSourceConfig) -> pd.DataFrame:
    """Read the selected columns of a spreadsheet or CSV file.

    Args:
        path: Resolved file path.
        spec: File description.

    Returns:
        Raw frame with the timestamp column and the mapped columns.

    Raises:
        DataError: If the file type is unsupported or columns are
            missing.
    """
    wanted = [spec.timestamp_column, *spec.columns]
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(
            path, sheet_name=spec.sheet or 0, engine="openpyxl"
        )
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        raise DataError(f"Unsupported file type '{suffix}' for {path}.")
    missing = [column for column in wanted if column not in raw.columns]
    if missing:
        raise DataError(
            f"Columns {missing} not found in {path}. "
            f"Available columns: {list(map(str, raw.columns))}."
        )
    return raw[wanted]


def load_file(
    spec: FileSourceConfig,
    path: Path,
    timezone: str,
    cache_dir: Path | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one file into a clean wall-clock frame.

    Rows whose timestamp cannot be parsed, such as summary rows at the
    end of a spreadsheet, are dropped. Values that are not numeric are
    turned into ``NaN``. Time zone aware timestamps are converted to
    the market time zone before the zone information is removed.

    Args:
        spec: File description.
        path: Resolved file path.
        timezone: Market time zone.
        cache_dir: Directory for parsed file caches, or ``None``.

    Returns:
        The frame indexed by wall-clock timestamps and a report.

    Raises:
        DataError: If the file is missing or has no valid rows.
    """
    if not path.is_file():
        raise DataError(f"Data file not found: {path}")
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / f"{path.stem}-{_cache_key(path, spec)}.pkl"
        if cache_path.is_file():
            cached = pd.read_pickle(cache_path)
            logger.info("Loaded %s from cache %s", path.name, cache_path.name)
            return cached["frame"], cached["report"]
    logger.info("Reading %s", path)
    raw = _read_raw(path, spec)
    stamps = pd.to_datetime(
        raw[spec.timestamp_column], errors="coerce", format="mixed"
    )
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_convert(timezone).dt.tz_localize(None)
    invalid = stamps.isna()
    dropped_rows = raw.loc[invalid, spec.timestamp_column].astype(str).tolist()
    frame = raw.loc[~invalid, list(spec.columns)].copy()
    coerced: dict[str, int] = {}
    for column in spec.columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        lost = int((numeric.isna() & frame[column].notna()).sum())
        if lost:
            coerced[spec.columns[column]] = lost
        frame[column] = numeric.astype(float)
    frame.index = pd.DatetimeIndex(stamps[~invalid], name="timestamp")
    frame = frame.rename(columns=spec.columns).sort_index(kind="mergesort")
    if frame.empty:
        raise DataError(f"No valid rows in {path}.")
    report = {
        "path": str(path),
        "rows_read": len(raw),
        "rows_with_invalid_timestamp": int(invalid.sum()),
        "invalid_timestamp_examples": dropped_rows[:5],
        "non_numeric_values": coerced,
        "first_timestamp": str(frame.index.min()),
        "last_timestamp": str(frame.index.max()),
    }
    if invalid.any():
        logger.warning(
            "Dropped %d row(s) without a valid timestamp from %s: %s",
            int(invalid.sum()),
            path.name,
            dropped_rows[:3],
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"frame": frame, "report": report}, cache_path)
    return frame, report
