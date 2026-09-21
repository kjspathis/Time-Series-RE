"""Typed experiment configuration with strict validation.

Configurations are YAML files that may inherit from other files with an
``extends`` key and may be overridden from the command line with dotted
``key=value`` pairs. The merged document is converted into dataclasses,
unknown keys are rejected and cross-field constraints are checked
before any data is loaded.
"""

import dataclasses
import datetime as dt
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from tsre.errors import ConfigError

SUPPORTED_RESOLUTIONS = (15, 30, 60)
SUPPORTED_SOURCES = ("rener", "nyiso", "utsd")
SUPPORTED_SCALERS = ("none", "standard", "minmax", "robust", "asinh")
SUPPORTED_OPTIMIZERS = ("adam", "adamw", "sgd")
SUPPORTED_LOSSES = ("mse", "mae", "huber", "smape")
SUPPORTED_SCHEDULERS = ("none", "step", "multistep", "cosine", "plateau")
SUPPORTED_WINDOWS = ("expanding", "rolling")
SUPPORTED_CALENDAR = (
    "slot",
    "day_of_week",
    "weekend",
    "day_of_year",
    "month",
    "holiday",
)
SUPPORTED_HOLIDAY_CALENDARS = ("GR", "US")
SUPPORTED_METRICS = ("mae", "rmse", "smape")


@dataclass
class ExperimentConfig:
    """General settings of an experiment.

    Attributes:
        name: Short identifier used in run directory names.
        seed: Seed for every random number generator.
        output_dir: Directory that receives run artifacts.
        device: Device name, see
            :func:`tsre.utils.runtime.resolve_device`.
        log_level: Minimum logging level.
        project_root: Base directory for relative paths. Filled in
            automatically with the nearest ancestor of the configuration
            file that contains ``pyproject.toml``.
    """

    name: str
    seed: int = 42
    output_dir: str = "runs"
    device: str = "auto"
    log_level: str = "INFO"
    project_root: str | None = None


@dataclass
class FileSourceConfig:
    """Description of one spreadsheet or CSV file.

    Attributes:
        path: Location of the file.
        timestamp_column: Column holding wall-clock timestamps.
        columns: Mapping from file column names to series names.
        sheet: Worksheet name for Excel files, first sheet if ``None``.
    """

    path: str
    timestamp_column: str
    columns: dict[str, str]
    sheet: str | None = None


@dataclass
class RenerSourceConfig:
    """Settings of the Greek market files source.

    Attributes:
        files: Files to merge. Earlier files take precedence and later
            files only fill values that are missing in earlier ones.
        cache_dir: Directory for parsed file caches, disabled if
            ``None``.
    """

    files: list[FileSourceConfig]
    cache_dir: str | None = "assets/cache"


@dataclass
class NYISOSourceConfig:
    """Settings of the NYISO public archive source.

    Attributes:
        start_date: First delivery day to download.
        end_date: Last delivery day to download.
        zone: Pricing zone whose prices are used.
        load_forecast_zone: Column of the ISO load forecast file.
        load_forecast_vintage_days: Age in days of the forecast file
            used for each delivery day.
        include_real_time: Whether to add real-time zonal prices.
        include_load_forecast: Whether to add the ISO load forecast.
        cache_dir: Directory for downloaded archives.
        base_url: Root of the NYISO public CSV archive.
        timeout_seconds: HTTP timeout for each download.
    """

    start_date: str
    end_date: str
    zone: str = "N.Y.C."
    load_forecast_zone: str = "N.Y.C."
    load_forecast_vintage_days: int = 1
    include_real_time: bool = True
    include_load_forecast: bool = True
    cache_dir: str = "assets/datasets/nyiso"
    base_url: str = "https://mis.nyiso.com/public/csv"
    timeout_seconds: float = 60.0


@dataclass
class UTSDSourceConfig:
    """Settings of the UTSD pretraining corpus source.

    Attributes:
        subset: UTSD configuration name, for example ``"UTSD-1G"``.
        shards: Indices of the Arrow shards to download.
        item_id_prefixes: Keep only series whose identifier starts with
            one of these prefixes. All series are kept if empty.
        max_series: Upper bound on the number of series kept.
        block_length: Number of steps that form one pseudo day.
        min_blocks: Minimum number of blocks for a series to be used.
        max_blocks: Keep only the most recent blocks of every series.
        valid_fraction: Trailing share of each series used for
            validation.
        cache_dir: Directory for downloaded shards.
        repo_id: Hugging Face dataset repository.
    """

    subset: str = "UTSD-1G"
    shards: list[int] = field(default_factory=lambda: [0])
    item_id_prefixes: list[str] = field(default_factory=list)
    max_series: int | None = 500
    block_length: int = 24
    min_blocks: int = 16
    max_blocks: int | None = None
    valid_fraction: float = 0.1
    cache_dir: str = "assets/datasets/utsd"
    repo_id: str = "thuml/UTSD"


@dataclass
class MissingDataConfig:
    """Thresholds that decide whether a delivery day becomes a sample.

    Attributes:
        max_missing_target_fraction: Largest share of missing target
            slots inside the delivery window.
        max_missing_past_fraction: Largest share of missing values of
            any single input series inside the lookback window.
        max_missing_future_fraction: Largest share of missing values of
            any single input series that is known for the delivery day.
    """

    max_missing_target_fraction: float = 0.0
    max_missing_past_fraction: float = 0.3
    max_missing_future_fraction: float = 0.0


@dataclass
class DataConfig:
    """Data selection and sample construction settings.

    Attributes:
        source: Name of the data source.
        markets_file: YAML file describing markets and exogenous series.
        target: Series to forecast.
        inputs: Series used as model inputs. The target is always added.
        calendar_features: Calendar encodings added to the inputs.
        holiday_calendar: Public holiday calendar for the ``holiday``
            feature.
        resolution_minutes: Length of one delivery slot.
        lookback_days: Number of past delivery days in each sample.
        start_date: Optional first delivery day to keep.
        end_date: Optional last delivery day to keep.
        missing: Missing data thresholds.
        rener: Settings of the Greek market files source.
        nyiso: Settings of the NYISO source.
        utsd: Settings of the UTSD source.
    """

    target: str
    source: str = "rener"
    markets_file: str = "configs/markets/henex.yaml"
    inputs: list[str] = field(default_factory=list)
    calendar_features: list[str] = field(
        default_factory=lambda: ["slot", "day_of_week", "day_of_year"]
    )
    holiday_calendar: str | None = None
    resolution_minutes: int = 60
    lookback_days: int = 7
    start_date: str | None = None
    end_date: str | None = None
    missing: MissingDataConfig = field(default_factory=MissingDataConfig)
    rener: RenerSourceConfig | None = None
    nyiso: NYISOSourceConfig | None = None
    utsd: UTSDSourceConfig | None = None


@dataclass
class SplitConfig:
    """Chronological train, validation and test split.

    Dates are inclusive last delivery days of each part. When dates are
    missing the fractions are applied to the ordered delivery days.

    Attributes:
        train_end: Last training delivery day.
        valid_end: Last validation delivery day.
        test_end: Last test delivery day.
        train_fraction: Share of days used for training.
        valid_fraction: Share of days used for validation.
    """

    train_end: str | None = None
    valid_end: str | None = None
    test_end: str | None = None
    train_fraction: float = 0.7
    valid_fraction: float = 0.1


@dataclass
class ModelConfig:
    """Forecaster selection.

    Attributes:
        name: Registered forecaster name.
        params: Keyword arguments of the forecaster.
        init_from: Run or model directory whose network weights
            initialise a neural forecaster.
        freeze_modules: Names of network submodules that are not
            trained after initialisation.
        residual_to: Series published for the delivery day whose spread
            to the target is forecast instead of the target level.
        clip_to_price_bounds: Whether forecasts are clipped to the
            market price limits.
    """

    name: str = "lstm"
    params: dict[str, Any] = field(default_factory=dict)
    init_from: str | None = None
    freeze_modules: list[str] = field(default_factory=list)
    residual_to: str | None = None
    clip_to_price_bounds: bool = True


@dataclass
class SchedulerConfig:
    """Learning rate scheduler settings.

    Attributes:
        name: Scheduler name.
        params: Keyword arguments passed to the scheduler.
    """

    name: str = "plateau"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EarlyStoppingConfig:
    """Early stopping on the validation loss.

    Attributes:
        patience: Epochs without improvement before training stops.
        min_delta: Smallest decrease that counts as an improvement.
    """

    patience: int = 20
    min_delta: float = 0.0


@dataclass
class TrainConfig:
    """Neural network training settings.

    Attributes:
        epochs: Maximum number of epochs.
        batch_size: Samples per optimisation step.
        optimizer: Optimiser name.
        learning_rate: Initial learning rate.
        weight_decay: L2 penalty or decoupled weight decay.
        momentum: Momentum of the SGD optimiser.
        loss: Training loss name.
        huber_delta: Threshold of the Huber loss.
        grad_clip_norm: Gradient norm limit, disabled if ``None``.
        feature_scaling: Scaler applied to every input series.
        target_scaling: Scaler applied to the target.
        num_workers: Data loader worker processes.
        log_every_epochs: Epoch interval of progress log lines.
        scheduler: Learning rate scheduler.
        early_stopping: Early stopping settings.
    """

    epochs: int = 300
    batch_size: int = 32
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    loss: str = "mae"
    huber_delta: float = 1.0
    grad_clip_norm: float | None = 1.0
    feature_scaling: str = "robust"
    target_scaling: str = "robust"
    num_workers: int = 0
    log_every_epochs: int = 10
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(
        default_factory=EarlyStoppingConfig
    )


@dataclass
class BacktestConfig:
    """Walk-forward backtest settings.

    Attributes:
        test_start: First delivery day that is forecast.
        test_end: Last delivery day that is forecast.
        refit_every_days: Days between model refits.
        window: ``"expanding"`` keeps all history, ``"rolling"`` keeps
            ``rolling_window_days`` days.
        rolling_window_days: Training window length of rolling refits.
        validation_days: Trailing training days used for early stopping
            of neural forecasters.
        benchmarks: Forecasters evaluated next to the model.
        reference: Benchmark used for relative metrics and tests.
    """

    test_start: str | None = None
    test_end: str | None = None
    refit_every_days: int = 30
    window: str = "expanding"
    rolling_window_days: int = 365
    validation_days: int = 42
    benchmarks: list[str] = field(
        default_factory=lambda: ["naive_similar_day", "naive_d1"]
    )
    reference: str = "naive_similar_day"


@dataclass
class WandbConfig:
    """Weights & Biases tracking settings.

    The API key is read from the ``WANDB_API_KEY`` environment variable
    and is never stored in configuration files.

    Attributes:
        enabled: Whether runs are logged to Weights & Biases.
        project: Project name.
        entity: Team or user name.
        run_name: Run name, the experiment name if ``None``.
        mode: ``"online"``, ``"offline"`` or ``"disabled"``.
    """

    enabled: bool = False
    project: str = "tsre"
    entity: str | None = None
    run_name: str | None = None
    mode: str = "online"


@dataclass
class TrackingConfig:
    """Experiment tracking settings.

    Attributes:
        wandb: Weights & Biases settings.
    """

    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class TuningConfig:
    """Hyperparameter search settings.

    Attributes:
        trials: Number of Optuna trials.
        timeout_seconds: Optional wall-clock limit of the search.
        metric: Validation metric that is minimised.
        search_space: Mapping from dotted configuration keys to
            distributions, see :mod:`tsre.tuning`.
    """

    trials: int = 20
    timeout_seconds: int | None = None
    metric: str = "mae"
    search_space: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    """Complete experiment configuration.

    Attributes:
        experiment: General settings.
        data: Data settings.
        split: Chronological split used by ``train``.
        model: Forecaster selection.
        train: Neural network training settings.
        backtest: Walk-forward backtest settings.
        tracking: Experiment tracking settings.
        tuning: Hyperparameter search settings.
    """

    experiment: ExperimentConfig
    data: DataConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)

    def resolve_path(self, value: str) -> Path:
        """Resolve a possibly relative path against the project root.

        Args:
            value: Absolute or project-relative path.

        Returns:
            Absolute path.
        """
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        root = Path(self.experiment.project_root or Path.cwd())
        return (root / path).resolve()


def find_project_root(start: Path) -> Path:
    """Find the nearest ancestor that contains ``pyproject.toml``.

    Args:
        start: File or directory to start from.

    Returns:
        The project root, or the current working directory if no
        ancestor contains ``pyproject.toml``.
    """
    current = start.resolve()
    candidates = [current, *current.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd()


def _load_yaml(path: Path, seen: tuple[Path, ...] = ()) -> DictConfig:
    """Load a YAML file and merge the files it extends.

    Args:
        path: Configuration file.
        seen: Files already on the inheritance chain.

    Returns:
        The merged configuration without the ``extends`` key.

    Raises:
        ConfigError: If a file is missing, unreadable or inherits from
            itself.
    """
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(item) for item in (*seen, path))
        raise ConfigError(f"Circular 'extends' chain: {chain}")
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        document = OmegaConf.load(path)
    except (OSError, OmegaConfBaseException) as error:
        raise ConfigError(f"Cannot read {path}: {error}") from error
    if not isinstance(document, DictConfig):
        raise ConfigError(f"{path} must contain a mapping at the top level.")
    parents = document.pop("extends", None)
    if parents is None:
        return document
    parent_list = [parents] if isinstance(parents, str) else list(parents)
    merged = OmegaConf.create()
    for parent in parent_list:
        parent_path = path.parent / str(parent)
        merged = OmegaConf.merge(
            merged, _load_yaml(parent_path, (*seen, path))
        )
    return typing.cast(DictConfig, OmegaConf.merge(merged, document))


def _is_optional(annotation: Any) -> tuple[bool, Any]:
    """Split an ``X | None`` annotation into its parts.

    Args:
        annotation: Type annotation to inspect.

    Returns:
        Whether ``None`` is allowed and the remaining annotation.
    """
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        arguments = [
            arg for arg in typing.get_args(annotation) if arg is not type(None)
        ]
        if len(arguments) == 1:
            return True, arguments[0]
    return False, annotation


def _coerce(value: Any, annotation: Any, location: str) -> Any:
    """Convert a plain YAML value into the annotated type.

    Args:
        value: Value from the merged YAML document.
        annotation: Expected type.
        location: Dotted path used in error messages.

    Returns:
        The converted value.

    Raises:
        ConfigError: If the value does not match the annotation.
    """
    optional, annotation = _is_optional(annotation)
    if value is None:
        if optional or annotation is Any:
            return None
        raise ConfigError(f"'{location}' must not be null.")
    if annotation is Any:
        return value
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ConfigError(f"'{location}' must be a mapping.")
        return build_dataclass(typing.cast(type, annotation), value, location)
    origin = typing.get_origin(annotation)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"'{location}' must be a list.")
        (item_type,) = typing.get_args(annotation)
        return [
            _coerce(item, item_type, f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"'{location}' must be a mapping.")
        key_type, item_type = typing.get_args(annotation)
        return {
            _coerce(key, key_type, location): _coerce(
                item, item_type, f"{location}.{key}"
            )
            for key, item in value.items()
        }
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"'{location}' must be true or false.")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"'{location}' must be an integer.")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"'{location}' must be a number.")
        return float(value)
    if annotation is str:
        if isinstance(value, dt.date):
            return value.isoformat()
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            raise ConfigError(f"'{location}' must be a string.")
        return str(value)
    raise ConfigError(f"Unsupported annotation for '{location}'.")


def build_dataclass(cls: type, values: dict[str, Any], location: str) -> Any:
    """Instantiate a configuration dataclass from a plain mapping.

    Args:
        cls: Dataclass type to build.
        values: Mapping of field names to plain values.
        location: Dotted path used in error messages.

    Returns:
        The dataclass instance.

    Raises:
        ConfigError: If keys are unknown, required keys are missing or
            values have the wrong type.
    """
    hints = typing.get_type_hints(cls)
    known = {item.name: item for item in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(
            f"Unknown key(s) {unknown} in '{location}'. "
            f"Allowed keys: {sorted(known)}."
        )
    arguments: dict[str, Any] = {}
    for name, item in known.items():
        path = f"{location}.{name}"
        if name in values:
            arguments[name] = _coerce(values[name], hints[name], path)
        elif (
            item.default is dataclasses.MISSING
            and item.default_factory is dataclasses.MISSING
        ):
            raise ConfigError(f"Missing required key '{path}'.")
    return cls(**arguments)


def _parse_date(value: str | None, location: str) -> dt.date | None:
    """Parse an ISO date string from the configuration.

    Args:
        value: ISO formatted date or ``None``.
        location: Dotted path used in error messages.

    Returns:
        The parsed date or ``None``.

    Raises:
        ConfigError: If the string is not an ISO date.
    """
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError as error:
        raise ConfigError(f"'{location}' must be YYYY-MM-DD.") from error


def _require(condition: bool, message: str) -> None:
    """Raise a configuration error when a condition does not hold.

    Args:
        condition: Condition that must be true.
        message: Error message.

    Raises:
        ConfigError: If ``condition`` is false.
    """
    if not condition:
        raise ConfigError(message)


def _require_choice(value: str, choices: Sequence[str], location: str) -> None:
    """Check that a value is one of the allowed choices.

    Args:
        value: Value to check.
        choices: Allowed values.
        location: Dotted path used in error messages.

    Raises:
        ConfigError: If the value is not allowed.
    """
    _require(
        value in choices,
        f"'{location}' is '{value}', expected one of {list(choices)}.",
    )


def _ordered(dates: Sequence[dt.date | None]) -> bool:
    """Check that the given dates are strictly increasing.

    Args:
        dates: Dates where ``None`` entries are ignored.

    Returns:
        Whether the present dates are strictly increasing.
    """
    present = [item for item in dates if item is not None]
    return all(a < b for a, b in zip(present, present[1:], strict=False))


def validate_config(config: Config) -> None:
    """Check cross-field constraints of a configuration.

    Args:
        config: Configuration to validate.

    Raises:
        ConfigError: If any constraint is violated.
    """
    data = config.data
    _require_choice(data.source, SUPPORTED_SOURCES, "data.source")
    _require(
        getattr(data, data.source) is not None,
        f"'data.{data.source}' settings are required for this source.",
    )
    _require(
        data.resolution_minutes in SUPPORTED_RESOLUTIONS,
        f"'data.resolution_minutes' must be one of {SUPPORTED_RESOLUTIONS}.",
    )
    _require(data.lookback_days >= 1, "'data.lookback_days' must be >= 1.")
    for feature in data.calendar_features:
        _require_choice(feature, SUPPORTED_CALENDAR, "data.calendar_features")
    if "holiday" in data.calendar_features:
        _require(
            data.holiday_calendar in SUPPORTED_HOLIDAY_CALENDARS,
            "'data.holiday_calendar' must be set for the holiday feature.",
        )
    for name in ("target", "past", "future"):
        key = f"max_missing_{name}_fraction"
        share = getattr(data.missing, key)
        _require(0.0 <= share <= 1.0, f"'data.missing.{key}' not in [0, 1].")
    _require(
        _ordered(
            [
                _parse_date(data.start_date, "data.start_date"),
                _parse_date(data.end_date, "data.end_date"),
            ]
        ),
        "'data.start_date' must be before 'data.end_date'.",
    )
    if data.nyiso is not None:
        _require(
            _ordered(
                [
                    _parse_date(
                        data.nyiso.start_date, "data.nyiso.start_date"
                    ),
                    _parse_date(data.nyiso.end_date, "data.nyiso.end_date"),
                ]
            ),
            "'data.nyiso.start_date' must be before 'data.nyiso.end_date'.",
        )
    if data.utsd is not None:
        _require(data.utsd.block_length > 0, "'block_length' must be > 0.")
        _require(
            0.0 < data.utsd.valid_fraction < 1.0,
            "'data.utsd.valid_fraction' must be in (0, 1).",
        )

    split = config.split
    _require(
        _ordered(
            [
                _parse_date(split.train_end, "split.train_end"),
                _parse_date(split.valid_end, "split.valid_end"),
                _parse_date(split.test_end, "split.test_end"),
            ]
        ),
        "Split dates must be strictly increasing.",
    )
    _require(
        0.0 < split.train_fraction < 1.0
        and 0.0 <= split.valid_fraction < 1.0
        and split.train_fraction + split.valid_fraction < 1.0,
        "Split fractions must be positive and sum to less than 1.",
    )

    train = config.train
    _require(train.epochs >= 1, "'train.epochs' must be >= 1.")
    _require(train.batch_size >= 1, "'train.batch_size' must be >= 1.")
    _require(train.learning_rate > 0, "'train.learning_rate' must be > 0.")
    _require_choice(train.optimizer, SUPPORTED_OPTIMIZERS, "train.optimizer")
    _require_choice(train.loss, SUPPORTED_LOSSES, "train.loss")
    _require_choice(
        train.feature_scaling, SUPPORTED_SCALERS, "train.feature_scaling"
    )
    _require_choice(
        train.target_scaling, SUPPORTED_SCALERS, "train.target_scaling"
    )
    _require_choice(
        train.scheduler.name, SUPPORTED_SCHEDULERS, "train.scheduler.name"
    )
    _require(
        train.early_stopping.patience >= 1,
        "'train.early_stopping.patience' must be >= 1.",
    )

    backtest = config.backtest
    _require_choice(backtest.window, SUPPORTED_WINDOWS, "backtest.window")
    _require(
        backtest.refit_every_days >= 1,
        "'backtest.refit_every_days' must be >= 1.",
    )
    _require(
        backtest.validation_days >= 1,
        "'backtest.validation_days' must be >= 1.",
    )
    _require(
        _ordered(
            [
                _parse_date(backtest.test_start, "backtest.test_start"),
                _parse_date(backtest.test_end, "backtest.test_end"),
            ]
        ),
        "'backtest.test_start' must be before 'backtest.test_end'.",
    )
    _require(
        backtest.reference in backtest.benchmarks,
        "'backtest.reference' must be listed in 'backtest.benchmarks'.",
    )
    _require(
        not config.model.freeze_modules or bool(config.model.init_from),
        "'model.freeze_modules' requires 'model.init_from'; frozen "
        "modules would keep random weights.",
    )
    _require_choice(config.tuning.metric, SUPPORTED_METRICS, "tuning.metric")
    _require_choice(
        config.tracking.wandb.mode,
        ("online", "offline", "disabled"),
        "tracking.wandb.mode",
    )


def load_config(
    paths: Path | Sequence[Path], overrides: Sequence[str] = ()
) -> Config:
    """Load, merge, override and validate configuration files.

    Args:
        paths: One configuration file or several files merged in order,
            for example a market file followed by a model file.
        overrides: Dotted ``key=value`` overrides applied last.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: If the configuration is invalid.
    """
    files = [paths] if isinstance(paths, Path) else list(paths)
    if not files:
        raise ConfigError("At least one configuration file is required.")
    document = OmegaConf.create()
    for file in files:
        document = typing.cast(
            DictConfig, OmegaConf.merge(document, _load_yaml(file))
        )
    if overrides:
        try:
            override_document = OmegaConf.from_dotlist(list(overrides))
        except OmegaConfBaseException as error:
            raise ConfigError(f"Invalid override: {error}") from error
        document = typing.cast(
            DictConfig, OmegaConf.merge(document, override_document)
        )
    try:
        plain = OmegaConf.to_container(document, resolve=True)
    except OmegaConfBaseException as error:
        raise ConfigError(f"Cannot resolve configuration: {error}") from error
    if not isinstance(plain, dict):
        raise ConfigError("The configuration must be a mapping.")
    config = typing.cast(Config, build_dataclass(Config, plain, "config"))
    if config.experiment.project_root is None:
        config.experiment.project_root = str(
            find_project_root(files[0].parent)
        )
    validate_config(config)
    return config


def config_from_dict(values: dict[str, Any]) -> Config:
    """Build and validate a configuration from a plain mapping.

    Args:
        values: Mapping with the structure of :class:`Config`.

    Returns:
        The validated configuration.
    """
    config = typing.cast(Config, build_dataclass(Config, values, "config"))
    validate_config(config)
    return config


def config_to_dict(config: Config) -> dict[str, Any]:
    """Convert a configuration into plain Python containers.

    Args:
        config: Configuration to convert.

    Returns:
        Nested dictionaries and lists.
    """
    return dataclasses.asdict(config)


def save_config(config: Config, path: Path) -> None:
    """Write a configuration to a YAML file.

    Args:
        config: Configuration to save.
        path: Destination file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(config_to_dict(config)), path)
