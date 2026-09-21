"""Zero-shot forecasts with Google's TimesFM foundation models.

Version ``"3.0"`` uses :class:`timesfm.TimesFM3Forecaster`, which
accepts covariates. Input series that are only known up to earlier days
are passed as past-only covariates and series published for the
delivery day, including calendar features, as past-and-future
covariates. Version ``"2.5"`` uses the target history only. Checkpoints
are downloaded from the Hugging Face Hub on first use and cached.
"""

import logging
import math
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from tsre.data.calendar import CALENDAR_PREFIX
from tsre.data.samples import SampleSet
from tsre.errors import ConfigError, DependencyError
from tsre.models.base import ForecastContext, Forecaster

logger = logging.getLogger(__name__)

CHECKPOINTS = {
    "3.0": "google/timesfm-3.0-pytorch",
    "2.5": "google/timesfm-2.5-200m-pytorch",
}
PATCH_LENGTH = 32


def interpolate_rows(values: np.ndarray) -> np.ndarray:
    """Fill ``NaN`` entries of every row by linear interpolation.

    Leading and trailing gaps take the nearest observed value and rows
    without observations become zeros.

    Args:
        values: Array of shape ``(rows, steps)``.

    Returns:
        A filled copy.
    """
    filled = np.array(values, dtype=float, copy=True)
    steps = np.arange(filled.shape[1])
    for row in filled:
        known = np.isfinite(row)
        if not known.any():
            row[:] = 0.0
        elif not known.all():
            row[~known] = np.interp(steps[~known], steps[known], row[known])
    return filled


class TimesFMForecaster(Forecaster):
    """Zero-shot TimesFM forecaster."""

    name = "timesfm"
    _models: ClassVar[dict[tuple[str, str, str], Any]] = {}

    def __init__(
        self,
        context: ForecastContext,
        version: str | float = "3.0",
        checkpoint: str | None = None,
        use_covariates: bool = True,
        use_calendar_covariates: bool = True,
        batch_size: int = 16,
        use_znorm: bool = True,
    ) -> None:
        """Create the forecaster.

        Args:
            context: Shared resources.
            version: ``"3.0"`` or ``"2.5"``, numbers are accepted.
            checkpoint: Hugging Face repository or local checkpoint,
                the official checkpoint of the version if ``None``.
            use_covariates: Pass input series as covariates (3.0 only).
            use_calendar_covariates: Include calendar columns among the
                covariates.
            batch_size: Series per inference batch.
            use_znorm: Normalise target and covariates per series
                before inference (3.0 only).

        Raises:
            ConfigError: If the version is unsupported.
        """
        version = (
            f"{float(version):.1f}" if isinstance(version, float) else version
        )
        if version not in CHECKPOINTS:
            raise ConfigError(
                f"TimesFM version must be one of {list(CHECKPOINTS)}."
            )
        super().__init__(
            context,
            version=version,
            checkpoint=checkpoint,
            use_covariates=use_covariates,
            use_calendar_covariates=use_calendar_covariates,
            batch_size=batch_size,
            use_znorm=use_znorm,
        )
        self.version = version
        self.checkpoint = checkpoint or CHECKPOINTS[version]
        self.use_covariates = use_covariates and version == "3.0"
        self.use_calendar_covariates = use_calendar_covariates
        self.batch_size = batch_size
        self.use_znorm = use_znorm

    def _model(self, context_length: int, horizon: int) -> Any:
        """Load the model once per process.

        Args:
            context_length: Longest context passed to the model.
            horizon: Forecast horizon.

        Returns:
            The TimesFM forecaster object.

        Raises:
            DependencyError: If ``timesfm`` is not installed.
        """
        device = self.context.device.type
        key = (
            self.version,
            self.checkpoint,
            f"{device}:{context_length}:{horizon}",
        )
        if key in self._models:
            return self._models[key]
        try:
            import timesfm
        except ImportError as error:
            raise DependencyError(
                "TimesFM requires the 'timesfm' extra: "
                "pip install 'tsre[timesfm]'."
            ) from error
        logger.info(
            "Loading TimesFM %s from %s", self.version, self.checkpoint
        )
        if self.version == "3.0":
            model = timesfm.TimesFM3Forecaster.from_pretrained(
                self.checkpoint,
                device=device,
                per_core_batch_size=self.batch_size,
            )
        else:
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                self.checkpoint, torch_compile=False
            )
            model.compile(
                timesfm.ForecastConfig(
                    max_context=math.ceil(context_length / PATCH_LENGTH)
                    * PATCH_LENGTH,
                    max_horizon=horizon,
                    normalize_inputs=True,
                    per_core_batch_size=self.batch_size,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=False,
                    fix_quantile_crossing=True,
                )
            )
        self._models[key] = model
        return model

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """TimesFM is used zero-shot and needs no fitting.

        Args:
            train: Ignored.
            valid: Ignored.

        Returns:
            Description of the checkpoint.
        """
        return {"checkpoint": self.checkpoint, "zero_shot": True}

    def _covariates(
        self, samples: SampleSet
    ) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
        """Arrange input series as TimesFM covariates.

        Args:
            samples: Forecast samples.

        Returns:
            Past-only and past-and-future covariates per sample.
        """
        n = len(samples)
        if not self.use_covariates:
            return [None] * n, [None] * n

        def keep(name: str) -> bool:
            """Whether a column is used as covariate."""
            if name == samples.target_name:
                return False
            return self.use_calendar_covariates or not name.startswith(
                CALENDAR_PREFIX
            )

        past_only = [
            column
            for column, name in enumerate(samples.past_names)
            if keep(name) and name not in samples.future_names
        ]
        both = [
            (samples.past_names.index(name), column)
            for column, name in enumerate(samples.future_names)
            if keep(name)
        ]
        past_list: list[np.ndarray | None] = []
        both_list: list[np.ndarray | None] = []
        for row in range(n):
            if past_only:
                past_list.append(
                    interpolate_rows(samples.past[row][:, past_only].T)
                )
            else:
                past_list.append(None)
            if both:
                history = samples.past[row][:, [p for p, _ in both]]
                ahead = samples.future[row][:, [f for _, f in both]]
                joined = np.concatenate([history, ahead], axis=0).T
                both_list.append(interpolate_rows(joined))
            else:
                both_list.append(None)
        return past_list, both_list

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast the delivery day of every sample.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.
        """
        horizon = samples.slots_per_day
        if len(samples) == 0:
            return np.zeros((0, horizon))
        history = samples.past[:, :, samples.target_past_index].astype(float)
        context_length = history.shape[1]
        model = self._model(context_length, horizon)
        contexts = list(interpolate_rows(history))
        if self.version == "3.0":
            past_only, both = self._covariates(samples)
            outputs = model.predict_batch(
                contexts=contexts,
                horizon=horizon,
                past_only_covariates=past_only,
                past_future_covariates=both,
                use_znorm=self.use_znorm,
            )
            forecast = np.stack(
                [
                    np.asarray(item.forecast, dtype=float).reshape(-1)[
                        :horizon
                    ]
                    for item in outputs
                ]
            )
        else:
            points, _ = model.forecast(horizon=horizon, inputs=contexts)
            forecast = np.asarray(points, dtype=float)[:, :horizon]
        return self.mask_window(forecast, samples)

    def save_state(self, directory: Path) -> None:
        """Nothing to store for a zero-shot model.

        Args:
            directory: Target directory.
        """

    def load_state(self, directory: Path) -> None:
        """Nothing to restore for a zero-shot model.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
