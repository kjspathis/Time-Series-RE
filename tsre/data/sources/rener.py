"""Greek day-ahead and intraday auction data stored in local files."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from tsre.config import RenerSourceConfig
from tsre.data.sources.files import load_file


def load_rener_frames(
    settings: RenerSourceConfig,
    timezone: str,
    resolve: Callable[[str], Path],
) -> tuple[list[pd.DataFrame], dict[str, Any]]:
    """Load every configured file of the Greek market source.

    Args:
        settings: Source settings.
        timezone: Market time zone.
        resolve: Function resolving configuration paths.

    Returns:
        Frames in precedence order and a report per file.
    """
    cache_dir = (
        None if settings.cache_dir is None else resolve(settings.cache_dir)
    )
    frames = []
    reports = []
    for spec in settings.files:
        frame, report = load_file(
            spec, resolve(spec.path), timezone, cache_dir
        )
        frames.append(frame)
        reports.append(report)
    return frames, {"files": reports}
