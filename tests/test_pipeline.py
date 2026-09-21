"""End-to-end tests of the command line pipeline on synthetic data."""

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from tests.conftest import base_config_dict
from tsre.cli import EXIT_ERROR, main


def write_config(directory: Path, **updates: object) -> Path:
    """Write a synthetic configuration file.

    Args:
        directory: Temporary project directory.
        **updates: Dotted keys and values applied to the configuration.

    Returns:
        Path of the YAML file.
    """
    values = OmegaConf.create(base_config_dict(directory))
    for key, value in updates.items():
        OmegaConf.update(values, key.replace("__", "."), value, merge=False)
    path = directory / "config.yaml"
    OmegaConf.save(values, path)
    return path


def only_run(directory: Path, suffix: str) -> Path:
    """Return the single run directory ending with a suffix.

    Args:
        directory: Project directory.
        suffix: Command suffix of the run directory.

    Returns:
        The run directory.
    """
    runs = sorted((directory / "runs").glob(f"*{suffix}"))
    assert len(runs) == 1
    return runs[0]


def test_quality_train_predict_and_backtest(tmp_path: Path) -> None:
    """The main commands run end to end and write their artifacts."""
    config = write_config(tmp_path)
    assert main(["quality", "--config", str(config)]) == 0
    assert (only_run(tmp_path, "quality") / "quality.md").is_file()

    assert main(["train", "--config", str(config)]) == 0
    train_run = only_run(tmp_path, "train")
    metrics = json.loads((train_run / "metrics.json").read_text())
    assert metrics["summary"]["lear"]["rmae"] < 1.0
    assert (train_run / "model" / "forecaster.json").is_file()

    output = tmp_path / "forecast.csv"
    code = main(
        [
            "predict",
            "--run",
            str(train_run),
            "--date",
            "2024-03-30",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    forecast = pd.read_csv(output)
    assert len(forecast) == 24
    assert forecast["forecast"].notna().all()

    assert main(["backtest", "--config", str(config)]) == 0
    backtest_run = only_run(tmp_path, "backtest")
    folds = json.loads((backtest_run / "backtest_report.json").read_text())[
        "folds"
    ]
    assert len(folds) == 2
    assert (backtest_run / "forecasts.csv").is_file()


def test_predict_fails_without_required_inputs(tmp_path: Path) -> None:
    """A forecast beyond the available exogenous data is refused."""
    config = write_config(tmp_path)
    assert main(["train", "--config", str(config)]) == 0
    train_run = only_run(tmp_path, "train")
    code = main(["predict", "--run", str(train_run), "--date", "2024-04-02"])
    assert code == EXIT_ERROR


def test_neural_quarter_hour_training_and_spread(tmp_path: Path) -> None:
    """A neural spread model trains on quarter-hour slots."""
    config = write_config(
        tmp_path,
        data__target="IDA1",
        data__resolution_minutes=15,
        model__name="lstm",
        model__residual_to="DAM",
        model__params={"hidden_size": 8, "embedding_size": 8},
        backtest__benchmarks=["naive_similar_day", "naive_series:DAM"],
        backtest__reference="naive_series:DAM",
    )
    assert main(["train", "--config", str(config)]) == 0
    run = only_run(tmp_path, "train")
    forecasts = pd.read_csv(run / "forecasts.csv")
    assert forecasts.groupby("delivery_day").size().max() == 96
    assert (run / "plots" / "training_history.png").is_file()
    manifest = json.loads((run / "model" / "forecaster.json").read_text())
    assert manifest["residual_to"] == "DAM"
    output = tmp_path / "ida1.csv"
    date = dt.date(2024, 3, 30).isoformat()
    assert (
        main(
            [
                "predict",
                "--run",
                str(run),
                "--date",
                date,
                "--output",
                str(output),
            ]
        )
        == 0
    )


def test_tuning_writes_the_best_configuration(tmp_path: Path) -> None:
    """Optuna searches on validation days and stores the best setup."""
    pytest.importorskip("optuna")
    config = write_config(
        tmp_path,
        model__name="gbm",
        tuning__trials=2,
        tuning__search_space={
            "model.params.max_iter": {"type": "int", "low": 20, "high": 40}
        },
    )
    assert main(["tune", "--config", str(config)]) == 0
    run = only_run(tmp_path, "tune")
    best = json.loads((run / "best.json").read_text())
    assert 20 <= best["params"]["model.params.max_iter"] <= 40
    assert (run / "best_config.yaml").is_file()


def test_invalid_configuration_exits_with_error(tmp_path: Path) -> None:
    """Configuration errors produce a non-zero exit code."""
    config = write_config(tmp_path)
    assert (
        main(["train", "--config", str(config), "train.epochs=0"])
        == EXIT_ERROR
    )


def test_compare_ranks_runs_on_common_slots(tmp_path: Path) -> None:
    """Backtest runs of one target are merged and ranked."""
    config = write_config(tmp_path)
    assert main(["backtest", "--config", str(config)]) == 0
    assert main(["backtest", "--config", str(config), "model.name=gbm"]) == 0
    lear_run = only_run(tmp_path, "lear-backtest")
    gbm_run = only_run(tmp_path, "gbm-backtest")
    output = tmp_path / "comparison.md"
    code = main(
        [
            "compare",
            "--run",
            f"LEAR={lear_run}",
            "--run",
            str(gbm_run),
            "--reference",
            "naive_similar_day",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    evaluation = json.loads(output.with_suffix(".json").read_text())
    assert {"LEAR", "synthetic-gbm", "naive_similar_day"} <= set(
        evaluation["summary"]
    )
    assert "| 1 |" in output.read_text()
    assert main(["compare", "--run", str(lear_run), "--reference", "x"]) == 2


def test_run_directories_never_collide(tmp_path: Path) -> None:
    """Runs started in the same microsecond get separate directories."""
    from tsre.utils.runtime import create_run_directory

    first = create_run_directory(tmp_path, "study")
    second = tmp_path / first.name
    assert second.exists()
    again = create_run_directory(tmp_path, "study")
    assert again != first
