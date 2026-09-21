"""Tests of forecasters, networks and the training loop."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.conftest import make_grid
from tsre.config import MissingDataConfig
from tsre.data.samples import SampleSet, build_samples, make_feature_plan
from tsre.errors import ConfigError, ModelError
from tsre.markets import MarketCatalog
from tsre.models.base import ForecastContext, Forecaster
from tsre.models.registry import (
    create_forecaster,
    load_forecaster,
    parse_benchmark,
    save_forecaster,
)
from tsre.models.timesfm import TimesFMForecaster, interpolate_rows
from tsre.training.trainer import Trainer


def build(
    catalog: MarketCatalog,
    target: str = "DAM",
    inputs: tuple[str, ...] = ("DAM", "IDA1", "res"),
    resolution: int = 60,
    n_days: int = 90,
) -> SampleSet:
    """Build synthetic samples.

    Args:
        catalog: Market catalog.
        target: Target series.
        inputs: Input series.
        resolution: Slot length.
        n_days: Days in the grid.

    Returns:
        Samples of every complete day.
    """
    plan = make_feature_plan(
        catalog,
        target,
        list(inputs),
        ["slot", "day_of_week"],
        None,
        resolution,
        7,
    )
    samples, _ = build_samples(
        make_grid(n_days, resolution), plan, MissingDataConfig()
    )
    return samples


def mae(samples: SampleSet, forecast: np.ndarray) -> float:
    """Mean absolute error over present slots.

    Args:
        samples: Samples with targets.
        forecast: Forecasts.

    Returns:
        The error.
    """
    return float(np.nanmean(np.abs(forecast - samples.target)))


def test_naive_benchmarks(
    context: ForecastContext, catalog: MarketCatalog
) -> None:
    """Naive forecasts repeat the expected days and series."""
    samples = build(catalog, target="IDA1", inputs=("IDA1", "DAM"))
    day1 = create_forecaster("naive_d1", context).predict(samples)
    np.testing.assert_allclose(day1, samples.past_day(1, "IDA1"))
    similar = create_forecaster("naive_similar_day", context).predict(samples)
    weekly = np.isin(samples.weekdays, [0, 5, 6])
    np.testing.assert_allclose(
        similar[weekly], samples.past_day(7, "IDA1")[weekly]
    )
    np.testing.assert_allclose(similar[~weekly], day1[~weekly])
    name, params = parse_benchmark("naive_series:DAM")
    same_day = create_forecaster(name, context, params).predict(samples)
    np.testing.assert_allclose(
        same_day, samples.future[:, :, samples.future_names.index("DAM")]
    )


def test_naive_series_needs_published_series(
    context: ForecastContext, catalog: MarketCatalog
) -> None:
    """The same-day benchmark refuses series not yet published."""
    samples = build(catalog, target="DAM", inputs=("DAM", "IDA1"))
    with pytest.raises(ModelError, match="IDA1"):
        create_forecaster("naive_series", context, {"series": "IDA1"}).predict(
            samples
        )


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("lear", {}),
        ("gbm", {"max_iter": 60}),
        ("lstm", {"hidden_size": 16, "embedding_size": 8}),
        (
            "daily_transformer",
            {"d_model": 16, "num_heads": 2, "num_layers": 1},
        ),
    ],
)
def test_forecasters_learn_and_round_trip(
    tmp_path: Path,
    context: ForecastContext,
    catalog: MarketCatalog,
    name: str,
    params: dict[str, Any],
) -> None:
    """Forecasters fit, beat noise and restore identical predictions."""
    samples = build(catalog)
    train, test = (
        samples.subset(np.arange(60)),
        samples.subset(np.arange(60, len(samples))),
    )
    forecaster = create_forecaster(name, context, params)
    forecaster.fit(
        train.subset(np.arange(50)), train.subset(np.arange(50, 60))
    )
    forecast = forecaster.predict(test)
    assert forecast.shape == test.target.shape
    assert mae(test, forecast) < float(np.nanstd(test.target))
    save_forecaster(forecaster, name, params, tmp_path / name)
    restored = load_forecaster(tmp_path / name, context)
    np.testing.assert_allclose(
        restored.predict(test), forecast, rtol=1e-5, atol=1e-4
    )


def test_lear_beats_naive_on_synthetic_prices(
    context: ForecastContext, catalog: MarketCatalog
) -> None:
    """LEAR exploits same-day exogenous information."""
    samples = build(catalog)
    train, test = (
        samples.subset(np.arange(60)),
        samples.subset(np.arange(60, len(samples))),
    )
    lear = create_forecaster("lear", context)
    lear.fit(train)
    naive = create_forecaster("naive_similar_day", context).predict(test)
    assert mae(test, lear.predict(test)) < mae(test, naive)


@pytest.mark.parametrize(
    "architecture", ["informer", "autoformer", "time_series_transformer"]
)
@pytest.mark.parametrize("resolution", [60, 15])
def test_huggingface_models_train_and_predict(
    context: ForecastContext,
    catalog: MarketCatalog,
    architecture: str,
    resolution: int,
) -> None:
    """Hugging Face models run at hourly and quarter-hourly slots."""
    samples = build(
        catalog,
        target="IDA3",
        inputs=("IDA3", "DAM"),
        resolution=resolution,
        n_days=30,
    )
    params = {
        "d_model": 8,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "ffn_dim": 8,
        "num_parallel_samples": 3,
    }
    forecaster = create_forecaster(architecture, context, params)
    forecaster.fit(
        samples.subset(np.arange(15)), samples.subset(np.arange(15, 20))
    )
    forecast = forecaster.predict(samples.subset(np.arange(20, len(samples))))
    half = samples.slots_per_day // 2
    assert np.isnan(forecast[:, :half]).all()
    assert np.isfinite(forecast[:, half:]).all()


def test_unknown_names_and_parameters(context: ForecastContext) -> None:
    """Misconfigured forecasters fail at construction."""
    with pytest.raises(ConfigError, match="Unknown forecaster"):
        create_forecaster("prophet", context)
    with pytest.raises(ConfigError, match="alpha"):
        create_forecaster("lear", context, {"alpha": 0.1})
    with pytest.raises(ConfigError, match="hidden"):
        create_forecaster("lstm", context, {"hidden": 3})


class _Echo(Forecaster):
    """Forecaster returning the future value of the reference series."""

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Record the mean training target."""
        self.params["mean"] = float(np.nanmean(train.target))
        return {}

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast the recorded mean."""
        return np.full(samples.target.shape, self.params["mean"])


def test_spread_wrapper(
    context: ForecastContext, catalog: MarketCatalog
) -> None:
    """Spread forecasts fit differences and add the reference back."""
    from tsre.models.spread import SpreadForecaster

    samples = build(catalog, target="IDA1", inputs=("IDA1", "DAM"))
    wrapper = SpreadForecaster(context, _Echo(context), "DAM")
    wrapper.fit(samples)
    reference = samples.future[:, :, samples.future_names.index("DAM")]
    spread = np.nanmean(samples.target - reference)
    np.testing.assert_allclose(
        wrapper.predict(samples), reference + spread, rtol=1e-6
    )
    with pytest.raises(ConfigError, match="IDA2"):
        SpreadForecaster(context, _Echo(context), "IDA2").fit(samples)


def test_pretrained_initialisation_and_freezing(
    tmp_path: Path, config_factory: Any, catalog: MarketCatalog
) -> None:
    """Matching weights are copied and frozen modules stay unchanged."""
    samples = build(catalog)
    source_context = ForecastContext(
        config_factory(), catalog, torch.device("cpu")
    )
    source = create_forecaster("lstm", source_context, {"hidden_size": 16})
    source.fit(
        samples.subset(np.arange(40)), samples.subset(np.arange(40, 50))
    )
    save_forecaster(
        source, "lstm", {"hidden_size": 16}, tmp_path / "pretrained" / "model"
    )
    config = config_factory()
    config.model.init_from = str(tmp_path / "pretrained")
    config.model.freeze_modules = ["encoder"]
    target_context = ForecastContext(config, catalog, torch.device("cpu"))
    fine_tuned = create_forecaster("lstm", target_context, {"hidden_size": 16})
    fine_tuned.fit(
        samples.subset(np.arange(40)), samples.subset(np.arange(40, 50))
    )
    for name, value in fine_tuned.network.encoder.state_dict().items():
        torch.testing.assert_close(
            value, source.network.encoder.state_dict()[name]
        )
    assert all(
        not p.requires_grad for p in fine_tuned.network.encoder.parameters()
    )


def test_trainer_restores_best_epoch_and_stops_early(
    config_factory: Any,
) -> None:
    """The network ends with its best weights and stops on a plateau."""

    class Oscillating(torch.nn.Module):
        """Network whose validation loss rises after the first epoch."""

        def __init__(self) -> None:
            """Create one trainable weight."""
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.steps = 0

        def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Loss rising with the number of evaluation passes."""
            if not self.training:
                self.steps += 1
                return self.weight * 0 + float(self.steps)
            return (self.weight - 1.0) ** 2

    config = config_factory().train
    config.epochs = 50
    config.early_stopping.patience = 3
    network = Oscillating()
    loader = torch.utils.data.DataLoader(
        [{"x": torch.zeros(1)} for _ in range(4)], batch_size=2
    )
    history = Trainer(config, torch.device("cpu")).fit(network, loader, loader)
    assert history.best_epoch == 1
    assert history.stopped_early
    assert len(history.epochs) == 4


def test_trainer_rejects_diverging_loss(config_factory: Any) -> None:
    """Non-finite losses stop training with a clear error."""

    class Diverging(torch.nn.Module):
        """Network with an infinite loss."""

        def __init__(self) -> None:
            """Create one trainable weight."""
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Return an infinite loss."""
            return self.weight * float("inf")

    loader = torch.utils.data.DataLoader([{"x": torch.zeros(1)}], batch_size=1)
    with pytest.raises(ModelError, match="diverged"):
        Trainer(config_factory().train, torch.device("cpu")).fit(
            Diverging(), loader, None
        )


def test_interpolate_rows() -> None:
    """Gaps are interpolated and empty rows become zeros."""
    values = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan], [np.nan] * 5])
    filled = interpolate_rows(values)
    np.testing.assert_allclose(filled[0], [1.0, 1.0, 2.0, 3.0, 3.0])
    np.testing.assert_allclose(filled[1], 0.0)


def test_timesfm_adapter_passes_covariates_by_availability(
    context: ForecastContext,
    catalog: MarketCatalog,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past-only and same-day covariates are routed separately."""
    samples = build(catalog, target="IDA1", inputs=("IDA1", "DAM", "IDA2"))
    captured: dict[str, Any] = {}

    class FakeOutput:
        """Forecast container of the fake model."""

        def __init__(self, horizon: int) -> None:
            """Store a constant forecast."""
            self.forecast = np.full(horizon, 42.0)

    class FakeModel:
        """Stand-in for :class:`timesfm.TimesFM3Forecaster`."""

        def predict_batch(self, **kwargs: Any) -> list[FakeOutput]:
            """Record the arguments and return constant forecasts."""
            captured.update(kwargs)
            return [FakeOutput(kwargs["horizon"]) for _ in kwargs["contexts"]]

    forecaster = TimesFMForecaster(context, use_calendar_covariates=False)
    monkeypatch.setattr(forecaster, "_model", lambda *_: FakeModel())
    forecast = forecaster.predict(samples)
    steps = samples.lookback_days * samples.slots_per_day
    assert np.all(forecast == 42.0)
    assert captured["contexts"][0].shape == (steps,)
    assert captured["past_only_covariates"][0].shape == (1, steps)
    assert captured["past_future_covariates"][0].shape == (1, steps + 24)
    assert not np.isnan(captured["past_future_covariates"][0]).any()


def test_ensemble_combines_and_round_trips(
    tmp_path: Path, context: ForecastContext, catalog: MarketCatalog
) -> None:
    """Ensembles average members and restore every member."""
    samples = build(catalog)
    train = samples.subset(np.arange(60))
    test = samples.subset(np.arange(60, len(samples)))
    params = {
        "members": [
            {"name": "lear"},
            {"name": "gbm", "params": {"max_iter": 40}},
        ],
        "weights": [0.75, 0.25],
    }
    ensemble = create_forecaster("ensemble", context, params)
    ensemble.fit(train.subset(np.arange(50)), train.subset(np.arange(50, 60)))
    members = [member.predict(test) for member in ensemble.members]
    expected = 0.75 * members[0] + 0.25 * members[1]
    np.testing.assert_allclose(ensemble.predict(test), expected, rtol=1e-6)
    save_forecaster(ensemble, "ensemble", params, tmp_path / "ensemble")
    restored = load_forecaster(tmp_path / "ensemble", context)
    np.testing.assert_allclose(
        restored.predict(test), expected, rtol=1e-5, atol=1e-4
    )
    with pytest.raises(ConfigError, match="two members"):
        create_forecaster("ensemble", context, {"members": [{"name": "lear"}]})


def test_timesfm_versions_accept_numbers(context: ForecastContext) -> None:
    """Numeric versions from command line overrides are understood."""
    assert TimesFMForecaster(context, version=2.5).version == "2.5"
    assert TimesFMForecaster(context, version=3.0).version == "3.0"
    with pytest.raises(ConfigError, match="version"):
        TimesFMForecaster(context, version="4.0")


def test_lear_does_not_extrapolate_beyond_training_targets(
    context: ForecastContext, catalog: MarketCatalog
) -> None:
    """Extreme inputs cannot push prices beyond the training range."""
    samples = build(catalog)
    train = samples.subset(np.arange(60))
    test = samples.subset(np.arange(60, len(samples)))
    lear = create_forecaster("lear", context)
    lear.fit(train)
    column = test.future_names.index("res")
    test.future[:, :, column] *= 1000.0
    forecast = lear.predict(test)
    assert np.nanmax(forecast) <= np.nanmax(train.target) + 1e-6
    assert np.nanmin(forecast) >= np.nanmin(train.target) - 1e-6


@pytest.mark.parametrize(
    "architecture", ["informer", "autoformer", "time_series_transformer"]
)
def test_huggingface_models_do_not_scale_twice(architecture: str) -> None:
    """The wrapped models keep the scaling applied by the pipeline."""
    from tsre.models.networks.huggingface import DEFAULTS

    assert DEFAULTS["scaling"] is False
