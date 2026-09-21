"""Hyperparameter search with Optuna on the validation split.

The search space maps dotted configuration keys to distributions::

    tuning:
      search_space:
        model.params.hidden_size:
          {type: int, low: 32, high: 256, log: true}
        train.learning_rate:
          {type: float, low: 1.0e-4, high: 1.0e-2, log: true}
        data.lookback_days: {type: categorical, choices: [7, 14]}

Each trial fits on the training split and is scored on the validation
split in market units. Test days are never used.
"""

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from tsre.config import Config, config_from_dict, config_to_dict
from tsre.data.loading import feature_plan, load_task_data
from tsre.data.samples import build_samples
from tsre.data.splits import chronological_split
from tsre.errors import ConfigError, DependencyError, ModelError
from tsre.evaluation.backtest import clip_forecast
from tsre.evaluation.metrics import point_metrics
from tsre.models.base import ForecastContext
from tsre.models.registry import create_forecaster
from tsre.pipeline import start_run
from tsre.utils.runtime import write_json

logger = logging.getLogger(__name__)


def _set_dotted(values: dict[str, Any], key: str, value: Any) -> None:
    """Assign a value inside nested dictionaries.

    Args:
        values: Nested dictionaries, modified in place.
        key: Dotted path.
        value: Value to assign.

    Raises:
        ConfigError: If an intermediate key is not a mapping.
    """
    parts = key.split(".")
    node = values
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise ConfigError(f"'{key}' does not point into a mapping.")
        node = child
    node[parts[-1]] = value


def _suggest(trial: Any, key: str, spec: dict[str, Any]) -> Any:
    """Draw a parameter value from its distribution.

    Args:
        trial: Optuna trial.
        key: Dotted configuration key.
        spec: Distribution with a ``type`` of ``int``, ``float`` or
            ``categorical``.

    Returns:
        The sampled value.

    Raises:
        ConfigError: If the distribution is invalid.
    """
    kind = spec.get("type")
    if kind == "int":
        return trial.suggest_int(
            key,
            int(spec["low"]),
            int(spec["high"]),
            log=bool(spec.get("log", False)),
        )
    if kind == "float":
        return trial.suggest_float(
            key,
            float(spec["low"]),
            float(spec["high"]),
            log=bool(spec.get("log", False)),
        )
    if kind == "categorical":
        return trial.suggest_categorical(key, list(spec["choices"]))
    raise ConfigError(f"Invalid distribution for '{key}': {spec}.")


def run_tune(config: Config) -> Path:
    """Search hyperparameters and store the best configuration.

    Args:
        config: Experiment configuration with a non-empty search space.

    Returns:
        The run directory.

    Raises:
        ConfigError: If the search space is empty or the split has no
            validation days.
        DependencyError: If Optuna is not installed.
    """
    try:
        import optuna
    except ImportError as error:
        raise DependencyError(
            "Tuning requires the 'tuning' extra: pip install 'tsre[tuning]'."
        ) from error
    if not config.tuning.search_space:
        raise ConfigError("'tuning.search_space' is empty.")
    run = start_run(config, "tune")
    task = load_task_data(config)
    base = config_to_dict(config)

    def objective(trial: Any) -> float:
        """Fit one configuration and score it on validation days."""
        values = copy.deepcopy(base)
        for key, spec in config.tuning.search_space.items():
            _set_dotted(values, key, _suggest(trial, key, dict(spec)))
        trial_config = config_from_dict(values)
        plan = feature_plan(trial_config, task.catalog)
        samples, _ = build_samples(task.grid, plan, trial_config.data.missing)
        masks = chronological_split(samples.dates, trial_config.split)
        if not masks.valid.any():
            raise ConfigError("Tuning needs validation days in 'split'.")
        train, valid = samples.subset(masks.train), samples.subset(masks.valid)
        context = ForecastContext(trial_config, task.catalog, run.device)
        model = create_forecaster(
            trial_config.model.name,
            context,
            trial_config.model.params,
            trial_config.model.residual_to,
        )
        if model.uses_validation:
            model.fit(train, valid)
        else:
            model.fit(train)
        bounds = task.catalog.get(trial_config.data.target).price_bounds
        forecast = clip_forecast(model.predict(valid), bounds)
        score = point_metrics(valid.target, forecast)[config.tuning.metric]
        if not np.isfinite(score):
            raise optuna.TrialPruned("No valid forecasts.")
        return float(score)

    sampler = optuna.samplers.TPESampler(seed=config.experiment.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=config.tuning.trials,
        timeout=config.tuning.timeout_seconds,
        catch=(ValueError, RuntimeError),
    )
    study.trials_dataframe().to_csv(run.run_dir / "trials.csv", index=False)
    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed:
        run.tracker.finish()
        raise ModelError(
            f"All {len(study.trials)} tuning trials failed; see "
            f"{run.run_dir / 'run.log'}."
        )
    best_values = copy.deepcopy(base)
    for key, value in study.best_params.items():
        _set_dotted(best_values, key, value)
    best_config = config_from_dict(best_values)
    best_config.tuning.search_space = {}
    OmegaConf.save(
        OmegaConf.create(config_to_dict(best_config)),
        run.run_dir / "best_config.yaml",
    )
    write_json(
        run.run_dir / "best.json",
        {"value": study.best_value, "params": study.best_params},
    )
    logger.info(
        "Best validation %s %.4f with %s",
        config.tuning.metric,
        study.best_value,
        study.best_params,
    )
    run.tracker.finish()
    return run.run_dir
