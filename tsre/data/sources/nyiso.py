"""NYISO day-ahead, real-time and load forecast data.

The NYISO public archive publishes one ZIP file per month and dataset,
each holding one CSV file per day with wall-clock timestamps in Eastern
prevailing time. The source downloads the required months into a local
cache and produces three series:

* ``DAM``: day-ahead zonal locational based marginal price,
* ``RT``: real-time zonal price averaged by the grid,
* ``LOAD_FORECAST``: ISO load forecast issued a configurable number of
  days before each delivery day.
"""

import datetime as dt
import io
import logging
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from tsre.config import NYISOSourceConfig
from tsre.errors import DataError

logger = logging.getLogger(__name__)

TIMESTAMP_FORMAT = "%m/%d/%Y %H:%M"
PRICE_COLUMN = "LBMP ($/MWHr)"
DATASETS = {
    "damlbmp": "{month}01damlbmp_zone_csv.zip",
    "rtlbmp": "{month}01rtlbmp_zone_csv.zip",
    "isolf": "{month}01isolf_csv.zip",
}
MAX_ATTEMPTS = 3


def month_starts(first: dt.date, last: dt.date) -> list[dt.date]:
    """List the first day of every month touched by a date range.

    Args:
        first: First day of the range.
        last: Last day of the range.

    Returns:
        First days of the months in chronological order.
    """
    months = []
    current = first.replace(day=1)
    while current <= last:
        months.append(current)
        current = (current + dt.timedelta(days=32)).replace(day=1)
    return months


def _download(url: str, destination: Path, timeout: float) -> None:
    """Download a file with retries.

    Args:
        url: Source URL.
        destination: Target file.
        timeout: Timeout of each request in seconds.

    Raises:
        DataError: If every attempt fails.
    """
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
        except requests.RequestException as error:
            last_error = error
            logger.warning("Download attempt %d of %s failed", attempt, url)
            time.sleep(2**attempt)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(response.content)
        temporary.replace(destination)
        return
    raise DataError(f"Could not download {url}: {last_error}")


def fetch_archive(
    dataset: str,
    month: dt.date,
    settings: NYISOSourceConfig,
    cache_dir: Path,
    today: dt.date | None = None,
) -> Path:
    """Return a cached monthly archive, downloading it when needed.

    Archives of the current or a future month are downloaded again
    because NYISO keeps appending files to them.

    Args:
        dataset: Dataset key of :data:`DATASETS`.
        month: First day of the month.
        settings: Source settings.
        cache_dir: Cache directory.
        today: Reference date, the current date if ``None``.

    Returns:
        Path of the local archive.
    """
    name = DATASETS[dataset].format(month=month.strftime("%Y%m"))
    destination = cache_dir / dataset / name
    reference = today or dt.date.today()
    is_open_month = month >= reference.replace(day=1)
    if destination.is_file() and not is_open_month:
        return destination
    url = f"{settings.base_url.rstrip('/')}/{dataset}/{name}"
    logger.info("Downloading %s", url)
    _download(url, destination, settings.timeout_seconds)
    return destination


def _read_members(archive: Path) -> list[tuple[str, pd.DataFrame]]:
    """Read every CSV member of a ZIP archive.

    Args:
        archive: Local archive path.

    Returns:
        Member names with their parsed frames, sorted by name.

    Raises:
        DataError: If the archive is corrupt.
    """
    try:
        with zipfile.ZipFile(archive) as bundle:
            names = sorted(
                name for name in bundle.namelist() if name.endswith(".csv")
            )
            return [
                (name, pd.read_csv(io.BytesIO(bundle.read(name))))
                for name in names
            ]
    except zipfile.BadZipFile as error:
        archive.unlink(missing_ok=True)
        raise DataError(f"Corrupt NYISO archive removed: {archive}") from error


def parse_zonal_prices(
    members: list[tuple[str, pd.DataFrame]], zone: str
) -> pd.Series:
    """Extract the prices of one zone from zonal price files.

    Args:
        members: Parsed CSV members of zonal price archives.
        zone: Zone name, for example ``"N.Y.C."``.

    Returns:
        Prices indexed by wall-clock timestamps.

    Raises:
        DataError: If the zone does not exist in the files.
    """
    parts = []
    for _, frame in members:
        rows = frame.loc[frame["Name"] == zone]
        if rows.empty:
            zones = sorted(frame["Name"].astype(str).unique())
            raise DataError(f"Zone '{zone}' not found. Zones: {zones}.")
        stamps = pd.to_datetime(rows["Time Stamp"], format=TIMESTAMP_FORMAT)
        parts.append(
            pd.Series(rows[PRICE_COLUMN].to_numpy(dtype=float), index=stamps)
        )
    return pd.concat(parts).sort_index(kind="mergesort")


def parse_load_forecast(
    members: list[tuple[str, pd.DataFrame]], zone: str, vintage_days: int
) -> pd.Series:
    """Select the load forecast issued ``vintage_days`` before delivery.

    Each daily file named ``YYYYMMDDisolf.csv`` holds forecasts for
    several days starting on the day in its name. For every delivery
    day the values of the file dated ``vintage_days`` earlier are used.

    Args:
        members: Parsed CSV members of load forecast archives.
        zone: Column of the zone, for example ``"N.Y.C."``.
        vintage_days: Age of the forecast file in days.

    Returns:
        Load forecast indexed by wall-clock timestamps.

    Raises:
        DataError: If the zone column does not exist.
    """
    parts = []
    for name, frame in members:
        if zone not in frame.columns:
            raise DataError(
                f"Load forecast zone '{zone}' not found in {name}. "
                f"Columns: {list(frame.columns)}."
            )
        file_day = pd.Timestamp(dt.datetime.strptime(name[:8], "%Y%m%d"))
        stamps = pd.to_datetime(frame["Time Stamp"], format=TIMESTAMP_FORMAT)
        wanted = stamps.dt.normalize() == file_day + pd.Timedelta(
            days=vintage_days
        )
        parts.append(
            pd.Series(
                frame.loc[wanted, zone].to_numpy(dtype=float),
                index=stamps[wanted],
            )
        )
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts).sort_index(kind="mergesort")


def load_nyiso_frames(
    settings: NYISOSourceConfig,
    resolve: Callable[[str], Path],
    today: dt.date | None = None,
) -> tuple[list[pd.DataFrame], dict[str, Any]]:
    """Download and parse the configured NYISO series.

    Args:
        settings: Source settings.
        resolve: Function resolving configuration paths.
        today: Reference date for cache refreshes.

    Returns:
        One frame per series and a report of the processed archives.
    """
    first = dt.date.fromisoformat(settings.start_date)
    last = dt.date.fromisoformat(settings.end_date)
    cache_dir = resolve(settings.cache_dir)
    months = month_starts(first, last)
    report: dict[str, Any] = {"months": [str(month) for month in months]}
    frames = []

    dam_members = []
    for month in months:
        archive = fetch_archive("damlbmp", month, settings, cache_dir, today)
        dam_members.extend(_read_members(archive))
    dam = parse_zonal_prices(dam_members, settings.zone)
    frames.append(dam.to_frame("DAM"))

    if settings.include_real_time:
        rt_members = []
        for month in months:
            archive = fetch_archive(
                "rtlbmp", month, settings, cache_dir, today
            )
            rt_members.extend(_read_members(archive))
        frames.append(
            parse_zonal_prices(rt_members, settings.zone).to_frame("RT")
        )

    if settings.include_load_forecast:
        vintage_first = first - dt.timedelta(
            days=settings.load_forecast_vintage_days
        )
        lf_members = []
        for month in month_starts(vintage_first, last):
            archive = fetch_archive("isolf", month, settings, cache_dir, today)
            lf_members.extend(_read_members(archive))
        load = parse_load_forecast(
            lf_members,
            settings.load_forecast_zone,
            settings.load_forecast_vintage_days,
        )
        frames.append(load.to_frame("LOAD_FORECAST"))

    window_start = pd.Timestamp(first)
    window_end = pd.Timestamp(last) + pd.Timedelta(days=1)
    clipped = [
        frame.loc[(frame.index >= window_start) & (frame.index < window_end)]
        for frame in frames
    ]
    report["rows"] = {str(frame.columns[0]): len(frame) for frame in clipped}
    return clipped, report
