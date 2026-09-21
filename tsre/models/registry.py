"""Construction, persistence and restoration of forecasters by name."""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tsre.errors import ConfigError, ModelError
from tsre.models.base import ForecastContext, Forecaster
from tsre.models.ensemble import EnsembleForecaster
from tsre.models.gbm import GradientBoostingForecaster
from tsre.models.lear import LEARForecaster
from tsre.models.naive import (
    NaiveDayForecaster,
    NaiveSeriesForecaster,
    SimilarDayForecaster,
)
from tsre.models.neural import NETWORKS, NeuralForecaster
from tsre.models.spread import SpreadForecaster
from tsre.models.timesfm import TimesFMForecaster
from tsre.utils.runtime import read_json, write_json

MANIFEST = "forecaster.json"

_BUILDERS: dict[str, tuple[type[Forecaster], dict[str, Any]]] = {
    "naive_d1": (NaiveDayForecaster, {"days_back": 1}),
    "naive_d7": (NaiveDayForecaster, {"days_back": 7}),
    "naive_similar_day": (SimilarDayForecaster, {}),
    "naive_series": (NaiveSeriesForecaster, {}),
    "lear": (LEARForecaster, {}),
    "gbm": (GradientBoostingForecaster, {}),
    "timesfm": (TimesFMForecaster, {}),
    "ensemble": (EnsembleForecaster, {}),
    **{
        architecture: (NeuralForecaster, {"architecture": architecture})
        for architecture in NETWORKS
    },
}


def available_forecasters() -> list[str]:
    """Names accepted by :func:`create_forecaster`.

    Returns:
        Sorted forecaster names.
    """
    return sorted(_BUILDERS)


def parse_benchmark(entry: str) -> tuple[str, dict[str, Any]]:
    """Parse a benchmark entry such as ``"naive_series:DAM"``.

    Args:
        entry: Forecaster name with an optional series argument.

    Returns:
        Forecaster name and parameters.
    """
    name, _, argument = entry.partition(":")
    return name, ({"series": argument} if argument else {})


def create_forecaster(
    name: str,
    context: ForecastContext,
    params: dict[str, Any] | None = None,
    residual_to: str | None = None,
) -> Forecaster:
    """Instantiate a forecaster by name.

    Args:
        name: Registered forecaster name.
        context: Shared resources.
        params: Forecaster parameters from the configuration.
        residual_to: Optional same-day series whose spread to the target
            is forecast instead of the target itself.

    Returns:
        The forecaster.

    Raises:
        ConfigError: If the name or parameters are invalid.
    """
    if name not in _BUILDERS:
        raise ConfigError(
            f"Unknown forecaster '{name}'. "
            f"Choose from {available_forecasters()}."
        )
    cls, fixed = _BUILDERS[name]
    arguments = {**(params or {}), **fixed}
    if cls is not NeuralForecaster:
        accepted = set(inspect.signature(cls.__init__).parameters)
        accepted -= {"self", "context"}
        unknown = sorted(set(arguments) - accepted)
        if unknown:
            raise ConfigError(
                f"Unknown parameter(s) {unknown} for '{name}'. "
                f"Allowed: {sorted(accepted)}."
            )
    if cls is EnsembleForecaster:
        arguments["builder"] = create_forecaster
    try:
        forecaster = cls(context, **arguments)
    except TypeError as error:
        raise ConfigError(
            f"Invalid parameters for '{name}': {error}"
        ) from error
    if residual_to is None:
        return forecaster
    return SpreadForecaster(context, forecaster, residual_to)


def forecaster_factory(
    name: str,
    context: ForecastContext,
    params: dict[str, Any] | None = None,
    residual_to: str | None = None,
) -> Callable[[], Forecaster]:
    """Create a factory that builds fresh forecasters.

    The forecaster is built once immediately so that configuration
    errors surface before any training starts.

    Args:
        name: Registered forecaster name.
        context: Shared resources.
        params: Forecaster parameters.
        residual_to: Optional same-day reference series.

    Returns:
        Callable returning a new unfitted forecaster.
    """
    create_forecaster(name, context, params, residual_to)
    return lambda: create_forecaster(name, context, params, residual_to)


def save_forecaster(
    forecaster: Forecaster,
    name: str,
    params: dict[str, Any],
    directory: Path,
    residual_to: str | None = None,
) -> None:
    """Persist a fitted forecaster.

    Args:
        forecaster: Fitted forecaster.
        name: Registered forecaster name.
        params: Parameters used to create it.
        directory: Target directory, created if needed.
        residual_to: Same-day reference series of a spread forecaster.
    """
    directory.mkdir(parents=True, exist_ok=True)
    write_json(
        directory / MANIFEST,
        {"name": name, "params": params, "residual_to": residual_to},
    )
    forecaster.save_state(directory)


def load_forecaster(directory: Path, context: ForecastContext) -> Forecaster:
    """Restore a forecaster saved by :func:`save_forecaster`.

    Args:
        directory: Model directory.
        context: Shared resources.

    Returns:
        The restored forecaster.

    Raises:
        ModelError: If the directory holds no saved forecaster.
    """
    manifest = directory / MANIFEST
    if not manifest.is_file():
        raise ModelError(f"No saved forecaster in {directory}.")
    meta = read_json(manifest)
    forecaster = create_forecaster(
        meta["name"], context, meta["params"], meta.get("residual_to")
    )
    forecaster.load_state(directory)
    return forecaster
