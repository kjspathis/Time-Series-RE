"""Market definitions and information availability rules.

Every series is described by the moment its values for a delivery day
``D`` become public, written relative to that day, for example
``"D-1 13:00"`` for day-ahead prices published at 13:00 on the previous
day. Markets that can be forecast additionally define the moment a
forecast for day ``D`` must be issued. A series value for delivery day
``X`` can be used for a forecast of day ``D`` only if it is published
no later than the issuance time, which yields an availability lag in
whole days for every pair of target and input series.
"""

import csv
import re
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from tsre.errors import ConfigError

MINUTES_PER_DAY = 1440
SERIES_KINDS = ("market", "exogenous")
_OFFSET_PATTERN = re.compile(
    r"^D(?:(?P<days>[+-]\d+))?\s+(?P<hh>\d{2}):(?P<mm>\d{2})$"
)
_CLOCK_PATTERN = re.compile(r"^(?P<hh>\d{2}):(?P<mm>\d{2})$")
_MATRIX_PATTERN = re.compile(r"^today(?:-(?P<lag>\d+))?$")


@dataclass(frozen=True)
class DayOffset:
    """A wall-clock moment relative to the start of a delivery day.

    Attributes:
        days: Whole days relative to the delivery day.
        minutes: Minutes after midnight of that day.
    """

    days: int
    minutes: int

    @classmethod
    def parse(cls, text: str) -> "DayOffset":
        """Parse an offset such as ``"D-1 13:00"`` or ``"D 10:30"``.

        Args:
            text: Offset expression.

        Returns:
            The parsed offset.

        Raises:
            ConfigError: If the expression is malformed.
        """
        match = _OFFSET_PATTERN.match(text.strip())
        if match is None:
            raise ConfigError(
                f"Invalid day offset '{text}', expected 'D-1 13:00' style."
            )
        hours, minutes = int(match["hh"]), int(match["mm"])
        if hours > 23 or minutes > 59:
            raise ConfigError(f"Invalid clock time in offset '{text}'.")
        return cls(int(match["days"] or 0), hours * 60 + minutes)

    @property
    def total_minutes(self) -> int:
        """Minutes between the delivery day start and this moment."""
        return self.days * MINUTES_PER_DAY + self.minutes

    def __str__(self) -> str:
        """Render the offset in the configuration syntax."""
        day = "D" if self.days == 0 else f"D{self.days:+d}"
        return f"{day} {self.minutes // 60:02d}:{self.minutes % 60:02d}"


@dataclass(frozen=True)
class SeriesSpec:
    """Metadata of one market or exogenous series.

    Attributes:
        name: Series name used throughout the configuration.
        kind: ``"market"`` or ``"exogenous"``.
        publication: Moment the values of a delivery day are published.
        issuance: Moment a forecast of a delivery day must be issued.
            Only markets that can be forecast define it.
        delivery_start_minute: First minute of the delivery window.
        delivery_end_minute: End minute of the delivery window.
        price_bounds: Market clearing price limits.
        description: Human readable description.
    """

    name: str
    kind: str
    publication: DayOffset
    issuance: DayOffset | None = None
    delivery_start_minute: int = 0
    delivery_end_minute: int = MINUTES_PER_DAY
    price_bounds: tuple[float, float] | None = None
    description: str = ""

    def delivery_mask(self, resolution_minutes: int) -> np.ndarray:
        """Flag the slots of a day that belong to the delivery window.

        Args:
            resolution_minutes: Slot length.

        Returns:
            Boolean array with one entry per slot of the day.
        """
        starts = np.arange(0, MINUTES_PER_DAY, resolution_minutes)
        return (starts >= self.delivery_start_minute) & (
            starts < self.delivery_end_minute
        )


def availability_lag(issuance: DayOffset, publication: DayOffset) -> int:
    """Compute how many days old the newest usable value is.

    Args:
        issuance: Issuance moment of the forecast of day ``D``.
        publication: Publication moment of a series for day ``X``
            relative to ``X``.

    Returns:
        ``k`` such that day ``D - k`` is the latest delivery day whose
        values are public at issuance. Negative values mean that values
        of later days are already known.
    """
    delta = issuance.total_minutes - publication.total_minutes
    return -(delta // MINUTES_PER_DAY)


@dataclass(frozen=True)
class MarketCatalog:
    """Collection of series specifications of one market area.

    Attributes:
        timezone: IANA time zone of the wall-clock timestamps.
        unit: Unit of market prices.
        series: Series specifications by name.
        availability_matrix: Optional CSV file with the reference
            availability matrix that the catalog must reproduce.
    """

    timezone: str
    unit: str
    series: dict[str, SeriesSpec]
    availability_matrix: Path | None = None

    def get(self, name: str) -> SeriesSpec:
        """Return the specification of a series.

        Args:
            name: Series name.

        Returns:
            The series specification.

        Raises:
            ConfigError: If the series is not defined.
        """
        try:
            return self.series[name]
        except KeyError as error:
            raise ConfigError(
                f"Series '{name}' is not defined in the market catalog. "
                f"Known series: {sorted(self.series)}."
            ) from error

    def target(self, name: str) -> SeriesSpec:
        """Return the specification of a series that can be forecast.

        Args:
            name: Series name.

        Returns:
            The series specification.

        Raises:
            ConfigError: If the series has no issuance time.
        """
        spec = self.get(name)
        if spec.issuance is None:
            raise ConfigError(
                f"Series '{name}' has no issuance time and cannot be a target."
            )
        return spec

    def lag(self, target: str, feature: str) -> int:
        """Availability lag of an input series for a target market.

        Args:
            target: Target series name.
            feature: Input series name.

        Returns:
            The availability lag in days.
        """
        issuance = typing.cast(DayOffset, self.target(target).issuance)
        return availability_lag(issuance, self.get(feature).publication)

    def lag_table(self, targets: list[str], features: list[str]) -> dict:
        """Availability lags for several targets and inputs.

        Args:
            targets: Target series names.
            features: Input series names.

        Returns:
            Nested mapping ``lags[target][feature]``.
        """
        return {
            target: {
                feature: self.lag(target, feature) for feature in features
            }
            for target in targets
        }


def _parse_clock(text: str, location: str) -> int:
    """Parse an ``HH:MM`` clock time, allowing ``24:00``.

    Args:
        text: Clock time.
        location: Name used in error messages.

    Returns:
        Minutes after midnight.

    Raises:
        ConfigError: If the time is malformed.
    """
    match = _CLOCK_PATTERN.match(str(text).strip())
    if match is None:
        raise ConfigError(f"'{location}' must be HH:MM, got '{text}'.")
    minutes = int(match["hh"]) * 60 + int(match["mm"])
    if minutes > MINUTES_PER_DAY or int(match["mm"]) > 59:
        raise ConfigError(f"'{location}' is outside the day: '{text}'.")
    return minutes


def _build_series(name: str, values: dict[str, Any]) -> SeriesSpec:
    """Create a series specification from its YAML mapping.

    Args:
        name: Series name.
        values: YAML mapping of the series.

    Returns:
        The series specification.

    Raises:
        ConfigError: If fields are unknown, missing or invalid.
    """
    allowed = {
        "kind",
        "publication",
        "issuance",
        "delivery_start",
        "delivery_end",
        "price_bounds",
        "description",
    }
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) {unknown} in series '{name}'.")
    kind = values.get("kind")
    if kind not in SERIES_KINDS:
        raise ConfigError(f"Series '{name}' needs kind in {SERIES_KINDS}.")
    if "publication" not in values:
        raise ConfigError(f"Series '{name}' needs a publication offset.")
    start = _parse_clock(values.get("delivery_start", "00:00"), name)
    end = _parse_clock(values.get("delivery_end", "24:00"), name)
    if start >= end:
        raise ConfigError(f"Delivery window of '{name}' is empty.")
    bounds = values.get("price_bounds")
    price_bounds = None
    if bounds is not None:
        if len(bounds) != 2 or float(bounds[0]) >= float(bounds[1]):
            raise ConfigError(f"Invalid price bounds for '{name}'.")
        price_bounds = (float(bounds[0]), float(bounds[1]))
    issuance = values.get("issuance")
    return SeriesSpec(
        name=name,
        kind=str(kind),
        publication=DayOffset.parse(str(values["publication"])),
        issuance=None if issuance is None else DayOffset.parse(str(issuance)),
        delivery_start_minute=start,
        delivery_end_minute=end,
        price_bounds=price_bounds,
        description=str(values.get("description", "")),
    )


def load_catalog(
    path: Path, project_root: Path | None = None
) -> MarketCatalog:
    """Load a market catalog and verify its reference matrix.

    Args:
        path: YAML file with ``timezone``, ``unit`` and ``series`` keys
            and an optional ``availability_matrix`` CSV path.
        project_root: Base directory of relative matrix paths.

    Returns:
        The market catalog.

    Raises:
        ConfigError: If the file is invalid or the catalog contradicts
            the reference availability matrix.
    """
    try:
        document = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    except (OSError, OmegaConfBaseException) as error:
        raise ConfigError(
            f"Cannot read market catalog {path}: {error}"
        ) from error
    if not isinstance(document, dict) or "series" not in document:
        raise ConfigError(f"Market catalog {path} needs a 'series' mapping.")
    unknown = sorted(
        set(document) - {"timezone", "unit", "series", "availability_matrix"}
    )
    if unknown:
        raise ConfigError(f"Unknown key(s) {unknown} in {path}.")
    series = {
        str(name): _build_series(str(name), dict(values))
        for name, values in dict(document["series"]).items()
    }
    matrix_value = document.get("availability_matrix")
    matrix_path = None
    if matrix_value is not None:
        matrix_path = Path(str(matrix_value))
        if not matrix_path.is_absolute():
            matrix_path = (project_root or path.parent) / matrix_path
    catalog = MarketCatalog(
        timezone=str(document.get("timezone", "UTC")),
        unit=str(document.get("unit", "")),
        series=series,
        availability_matrix=matrix_path,
    )
    if matrix_path is not None:
        verify_availability_matrix(
            catalog, read_availability_matrix(matrix_path)
        )
    return catalog


def read_availability_matrix(path: Path) -> dict[str, dict[str, int]]:
    """Read a reference availability matrix.

    The first column names the target market. Every other column is
    named ``"<series> available until"`` and holds ``today`` or
    ``today-<k>``.

    Args:
        path: CSV file.

    Returns:
        Nested mapping ``lags[target][series]``.

    Raises:
        ConfigError: If the file is missing or malformed.
    """
    if not path.is_file():
        raise ConfigError(f"Availability matrix not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ConfigError(f"Availability matrix {path} has no rows.")
    columns = [item.replace("available until", "").strip() for item in rows[0]]
    matrix: dict[str, dict[str, int]] = {}
    for row in rows[1:]:
        if not row:
            continue
        target = row[0].strip()
        matrix[target] = {}
        for column, cell in zip(columns[1:], row[1:], strict=True):
            match = _MATRIX_PATTERN.match(cell.strip())
            if match is None:
                raise ConfigError(f"Invalid availability '{cell}' in {path}.")
            matrix[target][column] = int(match["lag"] or 0)
    return matrix


def verify_availability_matrix(
    catalog: MarketCatalog, matrix: dict[str, dict[str, int]]
) -> None:
    """Check that the catalog reproduces a reference matrix.

    Args:
        catalog: Market catalog.
        matrix: Reference lags from :func:`read_availability_matrix`.

    Raises:
        ConfigError: If any derived lag differs from the reference.
    """
    mismatches = []
    for target, row in matrix.items():
        for feature, expected in row.items():
            derived = max(catalog.lag(target, feature), 0)
            if derived != expected:
                mismatches.append(
                    f"{target}<-{feature}: catalog {derived}, "
                    f"matrix {expected}"
                )
    if mismatches:
        raise ConfigError(
            "Market catalog contradicts the availability matrix: "
            + "; ".join(mismatches)
        )
