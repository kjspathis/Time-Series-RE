"""Tests of configuration loading and validation."""

from pathlib import Path

import pytest
import torch

from tests.conftest import PROJECT_ROOT, base_config_dict
from tsre.config import config_from_dict, load_config
from tsre.data.loading import load_market_catalog
from tsre.errors import ConfigError
from tsre.models.base import ForecastContext
from tsre.models.registry import available_forecasters, create_forecaster

MARKET_CONFIGS = sorted(
    (PROJECT_ROOT / "configs" / "rener").glob("ida?.yaml")
) + [PROJECT_ROOT / "configs" / "rener" / "dam.yaml"]
MODEL_CONFIGS = sorted((PROJECT_ROOT / "configs" / "models").glob("*.yaml"))


@pytest.mark.parametrize("market", MARKET_CONFIGS, ids=lambda path: path.stem)
@pytest.mark.parametrize("model", MODEL_CONFIGS, ids=lambda path: path.stem)
def test_shipped_market_and_model_configs_are_valid(
    market: Path, model: Path
) -> None:
    """Market and model configurations combine in every pairing."""
    config = load_config([market, model])
    assert config.model.name in available_forecasters()
    assert config.experiment.project_root == str(PROJECT_ROOT)
    catalog = load_market_catalog(config)
    context = ForecastContext(config, catalog, torch.device("cpu"))
    create_forecaster(
        config.model.name,
        context,
        config.model.params,
        config.model.residual_to,
    )


@pytest.mark.parametrize(
    "path",
    [
        PROJECT_ROOT / "configs" / "nyiso" / "dam.yaml",
        PROJECT_ROOT / "configs" / "utsd" / "pretrain_lstm.yaml",
        PROJECT_ROOT / "configs" / "rener" / "ida1_lstm_finetune.yaml",
    ],
    ids=lambda path: path.stem,
)
def test_other_shipped_configs_are_valid(path: Path) -> None:
    """Source specific configurations load without errors."""
    load_config(path)


def test_tuning_configs_merge() -> None:
    """Tuning search spaces merge on top of market and model files."""
    config = load_config(
        [
            PROJECT_ROOT / "configs" / "rener" / "dam.yaml",
            PROJECT_ROOT / "configs" / "models" / "lstm.yaml",
            PROJECT_ROOT / "configs" / "tuning" / "lstm.yaml",
        ]
    )
    assert "train.learning_rate" in config.tuning.search_space


def test_overrides_are_applied() -> None:
    """Dotted command line overrides change typed values."""
    config = load_config(
        PROJECT_ROOT / "configs" / "rener" / "dam.yaml",
        ["data.resolution_minutes=15", "backtest.refit_every_days=3"],
    )
    assert config.data.resolution_minutes == 15
    assert config.backtest.refit_every_days == 3


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    """Misspelled keys fail instead of being ignored."""
    values = base_config_dict(tmp_path)
    values["train"]["learning_rat"] = 0.1
    with pytest.raises(ConfigError, match="learning_rat"):
        config_from_dict(values)


def test_wrong_type_is_rejected(tmp_path: Path) -> None:
    """Values of the wrong type fail with their location."""
    values = base_config_dict(tmp_path)
    values["train"]["epochs"] = "many"
    with pytest.raises(ConfigError, match="config.train.epochs"):
        config_from_dict(values)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("data", "resolution_minutes", 45, "resolution_minutes"),
        ("split", "valid_end", "2024-01-01", "strictly increasing"),
        ("backtest", "reference", "naive_d7", "reference"),
        ("train", "loss", "hinge", "train.loss"),
    ],
)
def test_cross_field_constraints(
    tmp_path: Path, section: str, key: str, value: object, message: str
) -> None:
    """Invalid combinations are reported before data is loaded."""
    values = base_config_dict(tmp_path)
    values[section][key] = value
    with pytest.raises(ConfigError, match=message):
        config_from_dict(values)


def test_circular_extends_is_detected(tmp_path: Path) -> None:
    """Configuration files cannot inherit from themselves."""
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    first.write_text("extends: b.yaml\n", encoding="utf-8")
    second.write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(first)


def test_secrets_are_not_part_of_the_schema(tmp_path: Path) -> None:
    """Tracking credentials cannot be stored in configuration files."""
    values = base_config_dict(tmp_path)
    values["tracking"] = {"wandb": {"enabled": False, "token": "secret"}}
    with pytest.raises(ConfigError, match="token"):
        config_from_dict(values)


def test_frozen_modules_need_pretrained_weights(tmp_path: Path) -> None:
    """Freezing submodules without initial weights is rejected."""
    values = base_config_dict(tmp_path)
    values["model"] = {"name": "lstm", "freeze_modules": ["encoder"]}
    with pytest.raises(ConfigError, match="init_from"):
        config_from_dict(values)
