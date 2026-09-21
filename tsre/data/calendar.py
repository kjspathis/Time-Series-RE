"""Calendar features that are known in advance for any delivery day."""

import datetime as dt
from collections.abc import Sequence

import numpy as np
import pandas as pd
from dateutil.easter import EASTER_ORTHODOX, easter
from pandas.tseries.holiday import USFederalHolidayCalendar

from tsre.errors import ConfigError

CALENDAR_PREFIX = "cal_"


def greek_holidays(years: Sequence[int]) -> set[dt.date]:
    """Public holidays observed nationwide in Greece.

    Args:
        years: Calendar years to cover.

    Returns:
        Holiday dates.
    """
    days: set[dt.date] = set()
    for year in years:
        orthodox_easter = easter(year, EASTER_ORTHODOX)
        days.update(
            {
                dt.date(year, 1, 1),
                dt.date(year, 1, 6),
                orthodox_easter - dt.timedelta(days=48),
                dt.date(year, 3, 25),
                orthodox_easter - dt.timedelta(days=2),
                orthodox_easter,
                orthodox_easter + dt.timedelta(days=1),
                dt.date(year, 5, 1),
                orthodox_easter + dt.timedelta(days=50),
                dt.date(year, 8, 15),
                dt.date(year, 10, 28),
                dt.date(year, 12, 25),
                dt.date(year, 12, 26),
            }
        )
    return days


def us_holidays(years: Sequence[int]) -> set[dt.date]:
    """United States federal holidays.

    Args:
        years: Calendar years to cover.

    Returns:
        Holiday dates.
    """
    calendar = USFederalHolidayCalendar()
    holidays = calendar.holidays(
        start=f"{min(years)}-01-01", end=f"{max(years)}-12-31"
    )
    return {stamp.date() for stamp in holidays}


def holiday_dates(calendar: str, years: Sequence[int]) -> set[dt.date]:
    """Holidays of a supported calendar.

    Args:
        calendar: ``"GR"`` or ``"US"``.
        years: Calendar years to cover.

    Returns:
        Holiday dates.

    Raises:
        ConfigError: If the calendar is unknown.
    """
    if calendar == "GR":
        return greek_holidays(years)
    if calendar == "US":
        return us_holidays(years)
    raise ConfigError(f"Unknown holiday calendar '{calendar}'.")


def calendar_feature_names(features: Sequence[str]) -> list[str]:
    """Expand calendar feature groups into column names.

    Args:
        features: Feature groups from the configuration.

    Returns:
        Column names, each starting with :data:`CALENDAR_PREFIX`.
    """
    names = []
    for feature in features:
        if feature in ("weekend", "holiday"):
            names.append(f"{CALENDAR_PREFIX}{feature}")
        else:
            names.extend(
                [
                    f"{CALENDAR_PREFIX}{feature}_sin",
                    f"{CALENDAR_PREFIX}{feature}_cos",
                ]
            )
    return names


def calendar_features(
    dates: pd.DatetimeIndex,
    slots_per_day: int,
    features: Sequence[str],
    holiday_calendar: str | None = None,
) -> np.ndarray:
    """Compute calendar features for every day and slot.

    Args:
        dates: Delivery days.
        slots_per_day: Slots per delivery day.
        features: Feature groups from the configuration.
        holiday_calendar: Calendar of the ``holiday`` feature.

    Returns:
        Array of shape ``(days, slots_per_day, columns)`` following
        :func:`calendar_feature_names`.
    """
    n_days = len(dates)
    columns = []
    shape = (n_days, slots_per_day)
    for feature in features:
        if feature == "slot":
            angle = 2 * np.pi * np.arange(slots_per_day) / slots_per_day
            angle = np.broadcast_to(angle, shape)
        elif feature == "day_of_week":
            angle = 2 * np.pi * dates.dayofweek.to_numpy() / 7.0
            angle = np.broadcast_to(angle[:, None], shape)
        elif feature == "day_of_year":
            angle = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
            angle = np.broadcast_to(angle[:, None], shape)
        elif feature == "month":
            angle = 2 * np.pi * (dates.month.to_numpy() - 1) / 12.0
            angle = np.broadcast_to(angle[:, None], shape)
        elif feature == "weekend":
            flag = (dates.dayofweek.to_numpy() >= 5).astype(float)
            columns.append(np.broadcast_to(flag[:, None], shape))
            continue
        elif feature == "holiday":
            if holiday_calendar is None:
                raise ConfigError("The holiday feature needs a calendar.")
            years = sorted(set(dates.year.tolist())) or [dt.date.today().year]
            holidays = holiday_dates(holiday_calendar, years)
            flag = np.array(
                [stamp.date() in holidays for stamp in dates], dtype=float
            )
            columns.append(np.broadcast_to(flag[:, None], shape))
            continue
        else:
            raise ConfigError(f"Unknown calendar feature '{feature}'.")
        columns.extend([np.sin(angle), np.cos(angle)])
    if not columns:
        return np.zeros((n_days, slots_per_day, 0))
    return np.stack(columns, axis=-1).astype(float)
