"""Chronological splits and walk-forward backtest folds.

All splits operate on whole delivery days. A sample is assigned to a
split by its delivery day, while its lookback window may reach into
earlier splits because that history is public when the forecast is
issued. Training targets are always strictly earlier than the first
evaluated delivery day.
"""

import datetime as dt
from dataclasses import dataclass

import numpy as np

from tsre.config import BacktestConfig, SplitConfig
from tsre.errors import DataError


def _as_day(value: str | None) -> np.datetime64 | None:
    """Convert an optional ISO date into ``datetime64[D]``.

    Args:
        value: ISO date or ``None``.

    Returns:
        The date or ``None``.
    """
    return None if value is None else np.datetime64(value, "D")


@dataclass
class SplitMasks:
    """Boolean sample masks of a chronological split.

    Attributes:
        train: Training samples.
        valid: Validation samples.
        test: Test samples.
    """

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def chronological_split(dates: np.ndarray, config: SplitConfig) -> SplitMasks:
    """Assign samples to consecutive training, validation and test days.

    Args:
        dates: Delivery days of the samples.
        config: Split settings. Dates take precedence over fractions.

    Returns:
        Boolean masks of the three parts.

    Raises:
        DataError: If the training part would be empty.
    """
    days = np.asarray(dates, dtype="datetime64[D]")
    if config.train_end is not None:
        train_end = _as_day(config.train_end)
        valid_end = _as_day(config.valid_end)
        test_end = _as_day(config.test_end)
        train = days <= train_end
        if valid_end is None:
            valid = np.zeros(len(days), dtype=bool)
            boundary = train_end
        else:
            valid = (days > train_end) & (days <= valid_end)
            boundary = valid_end
        test = days > boundary
        if test_end is not None:
            test &= days <= test_end
    else:
        unique = np.unique(days)
        n_train = int(len(unique) * config.train_fraction)
        n_valid = int(len(unique) * config.valid_fraction)
        if n_train == 0:
            raise DataError("Not enough delivery days for a training split.")
        train_last = unique[n_train - 1]
        valid_last = unique[n_train + n_valid - 1] if n_valid else train_last
        train = days <= train_last
        valid = (days > train_last) & (days <= valid_last)
        test = days > valid_last
    if not train.any():
        raise DataError("The training split contains no samples.")
    return SplitMasks(train=train, valid=valid, test=test)


@dataclass
class Fold:
    """One refit of a walk-forward backtest.

    Attributes:
        index: Fold number.
        test_start: First forecast delivery day.
        test_end: Last forecast delivery day.
        train: Mask of samples used for fitting.
        valid: Mask of samples used for early stopping.
        test: Mask of forecast samples.
    """

    index: int
    test_start: dt.date
    test_end: dt.date
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def walk_forward_folds(
    dates: np.ndarray, config: BacktestConfig
) -> list[Fold]:
    """Create the refit schedule of a walk-forward backtest.

    Args:
        dates: Delivery days of all samples.
        config: Backtest settings.

    Returns:
        Folds in chronological order. Folds without forecast samples
        are skipped.

    Raises:
        DataError: If no fold has both training and test samples.
    """
    days = np.asarray(dates, dtype="datetime64[D]")
    if len(days) == 0:
        raise DataError("No samples available for the backtest.")
    first = _as_day(config.test_start) or np.sort(days)[len(days) // 2]
    last = _as_day(config.test_end) or days.max()
    step = np.timedelta64(config.refit_every_days, "D")
    folds = []
    start = first
    index = 0
    while start <= last:
        stop = min(start + step - np.timedelta64(1, "D"), last)
        test = (days >= start) & (days <= stop)
        history = days < start
        if config.window == "rolling":
            history &= days >= start - np.timedelta64(
                config.rolling_window_days, "D"
            )
        valid_from = start - np.timedelta64(config.validation_days, "D")
        valid = history & (days >= valid_from)
        train = history & ~valid
        if test.any() and train.any():
            folds.append(
                Fold(
                    index=index,
                    test_start=start.astype(dt.date),
                    test_end=stop.astype(dt.date),
                    train=train,
                    valid=valid,
                    test=test,
                )
            )
            index += 1
        start = start + step
    if not folds:
        raise DataError(
            "The backtest has no fold with training and test samples. "
            "Check 'backtest.test_start' and the data coverage."
        )
    return folds
