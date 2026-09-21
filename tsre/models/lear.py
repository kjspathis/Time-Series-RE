"""LASSO estimated autoregressive benchmark (LEAR).

The model follows Lago et al. (2021): one LASSO regression per delivery
slot on the full daily profiles of lagged market prices, the
exogenous series of selected days and day-of-week dummies. Market
series and the target are variance stabilised with the inverse
hyperbolic sine, exogenous series are standardised. Values that are not
published at issuance time are absent from the samples and therefore
never enter the design matrix.
"""

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LassoLarsIC
from sklearn.model_selection import TimeSeriesSplit

from tsre.data.calendar import CALENDAR_PREFIX
from tsre.data.samples import SampleSet
from tsre.data.scaling import SeriesScaler
from tsre.errors import ConfigError, ModelError
from tsre.models.base import ForecastContext, Forecaster
from tsre.utils.runtime import read_json, write_json

logger = logging.getLogger(__name__)

MIN_TRAINING_DAYS = 14


@dataclass
class _Block:
    """One group of design matrix columns.

    Attributes:
        series: Series name.
        days_back: Day offset, zero for the delivery day itself.
    """

    series: str
    days_back: int


class LEARForecaster(Forecaster):
    """Per-slot LASSO regression on lagged daily profiles."""

    name = "lear"

    def __init__(
        self,
        context: ForecastContext,
        market_lags: list[int] | None = None,
        exogenous_lags: list[int] | None = None,
        alpha_selection: str = "auto",
        cv_splits: int = 3,
        n_alphas: int = 30,
        max_iter: int = 5000,
        tol: float = 1e-3,
        n_jobs: int = -1,
        calibration_days: int | None = None,
        feature_resolution_minutes: int | None = None,
    ) -> None:
        """Create the forecaster.

        Args:
            context: Shared resources.
            market_lags: Day offsets used for market series.
            exogenous_lags: Day offsets used for exogenous series in
                addition to the delivery day when it is published.
            alpha_selection: ``"aic"`` (information criterion), ``"cv"``
                (time series cross-validation) or ``"auto"`` which uses
                the information criterion when there are more samples
                than features.
            cv_splits: Folds of the time series cross-validation.
            n_alphas: Candidate regularisation strengths for ``"cv"``.
            max_iter: Iteration limit of the solvers.
            tol: Convergence tolerance of the coordinate descent.
            n_jobs: Parallel slot fits, all cores if ``-1``.
            calibration_days: Use only the most recent training days.
            feature_resolution_minutes: Average input profiles to this
                resolution to reduce the number of features.

        Raises:
            ConfigError: If a parameter is invalid.
        """
        market_lags = market_lags or [1, 2, 3, 7]
        exogenous_lags = (
            exogenous_lags if exogenous_lags is not None else [1, 7]
        )
        super().__init__(
            context,
            market_lags=market_lags,
            exogenous_lags=exogenous_lags,
            alpha_selection=alpha_selection,
            cv_splits=cv_splits,
            n_alphas=n_alphas,
            max_iter=max_iter,
            tol=tol,
            n_jobs=n_jobs,
            calibration_days=calibration_days,
            feature_resolution_minutes=feature_resolution_minutes,
        )
        if alpha_selection not in ("auto", "aic", "cv"):
            raise ConfigError("'alpha_selection' must be auto, aic or cv.")
        self.market_lags = [int(lag) for lag in market_lags]
        self.exogenous_lags = [int(lag) for lag in exogenous_lags]
        self.alpha_selection = alpha_selection
        self.cv_splits = cv_splits
        self.n_alphas = n_alphas
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.calibration_days = calibration_days
        self.feature_resolution_minutes = feature_resolution_minutes
        self.blocks: list[_Block] = []
        self.scalers: dict[str, SeriesScaler] = {}
        self.target_scaler = SeriesScaler()
        self.keep_columns = np.zeros(0, dtype=bool)
        self.medians = np.zeros(0)
        self.column_mean = np.zeros(0)
        self.column_scale = np.ones(0)
        self.target_range = np.array([-np.inf, np.inf])
        self.coefficients = np.zeros((0, 0))
        self.intercepts = np.zeros(0)
        self.fitted_slots = np.zeros(0, dtype=bool)

    def _is_market(self, name: str) -> bool:
        """Whether a series is a market price series.

        Args:
            name: Series name.

        Returns:
            ``True`` for market series.
        """
        return self.context.catalog.get(name).kind == "market"

    def _plan_blocks(self, samples: SampleSet) -> list[_Block]:
        """Choose the column groups of the design matrix.

        Args:
            samples: Samples defining the available series.

        Returns:
            Column groups in design matrix order.
        """
        blocks = []
        series = [
            name
            for name in samples.past_names
            if not name.startswith(CALENDAR_PREFIX)
        ]
        for name in series:
            lags = (
                self.market_lags
                if self._is_market(name)
                else self.exogenous_lags
            )
            if name in samples.future_names:
                blocks.append(_Block(name, 0))
            blocks.extend(
                _Block(name, lag)
                for lag in lags
                if lag <= samples.lookback_days
            )
        return blocks

    def _aggregate(self, profile: np.ndarray, slots: int) -> np.ndarray:
        """Average daily profiles to the feature resolution.

        Args:
            profile: Array of shape ``(samples, slots)``.
            slots: Slots per day of the samples.

        Returns:
            Profiles at the feature resolution.

        Raises:
            ConfigError: If the feature resolution is incompatible.
        """
        if self.feature_resolution_minutes is None:
            return profile
        factor = self.feature_resolution_minutes * slots // 1440
        if factor < 1 or slots % factor:
            raise ConfigError(
                "'feature_resolution_minutes' must be a multiple of the "
                "data resolution that divides the day."
            )
        with np.errstate(invalid="ignore"):
            return np.nanmean(
                profile.reshape(len(profile), slots // factor, factor), axis=2
            )

    def _design(self, samples: SampleSet) -> np.ndarray:
        """Assemble the scaled design matrix.

        Args:
            samples: Samples to encode.

        Returns:
            Matrix with ``NaN`` for unavailable values.
        """
        slots = samples.slots_per_day
        parts = []
        for block in self.blocks:
            if block.days_back == 0:
                column = samples.future_names.index(block.series)
                profile = samples.future[:, :, column]
            else:
                profile = samples.past_day(block.days_back, block.series)
            scaled = self.scalers[block.series].transform(
                profile.astype(float)
            )
            parts.append(self._aggregate(scaled, slots))
        weekdays = np.eye(7)[samples.weekdays]
        parts.append(weekdays)
        return np.concatenate(parts, axis=1)

    def _estimator(self, n_samples: int, n_features: int) -> Any:
        """Create the LASSO estimator for one slot.

        Args:
            n_samples: Training rows.
            n_features: Training columns.

        Returns:
            An unfitted scikit-learn estimator.
        """
        use_ic = self.alpha_selection == "aic" or (
            self.alpha_selection == "auto" and n_samples > n_features + 10
        )
        if use_ic:
            return LassoLarsIC(criterion="aic", max_iter=self.max_iter)
        splits = max(2, min(self.cv_splits, n_samples // MIN_TRAINING_DAYS))
        return LassoCV(
            alphas=self.n_alphas,
            cv=TimeSeriesSplit(n_splits=splits),
            max_iter=self.max_iter,
            tol=self.tol,
        )

    def _fit_slot(
        self, design: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """Fit the LASSO model of one delivery slot.

        Args:
            design: Standardised design matrix.
            target: Transformed target of the slot with ``NaN`` gaps.

        Returns:
            Coefficients and intercept, or ``None`` if the slot has too
            few observations.
        """
        rows = np.isfinite(target)
        if rows.sum() < MIN_TRAINING_DAYS:
            return None
        estimator = self._estimator(int(rows.sum()), design.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            estimator.fit(design[rows], target[rows])
        return estimator.coef_, float(estimator.intercept_)

    def _prepare(self, design: np.ndarray) -> np.ndarray:
        """Impute and standardise a raw design matrix.

        Args:
            design: Design matrix restricted to the kept columns.

        Returns:
            Matrix without missing values and with unit variance
            columns on the training data.
        """
        filled = np.where(np.isfinite(design), design, self.medians)
        return (filled - self.column_mean) / self.column_scale

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Fit one LASSO model per delivery slot.

        Args:
            train: Training samples in chronological order.
            valid: Ignored; LEAR selects regularisation internally.

        Returns:
            Summary with the number of features and selected columns.

        Raises:
            ModelError: If there are too few training days.
        """
        order = np.argsort(train.dates)
        train = train.subset(order)
        if self.calibration_days is not None:
            first = train.dates.max() - np.timedelta64(
                self.calibration_days, "D"
            )
            train = train.subset(train.dates > first)
        if len(train) < MIN_TRAINING_DAYS:
            raise ModelError(
                f"LEAR needs at least {MIN_TRAINING_DAYS} training days."
            )
        self.blocks = self._plan_blocks(train)
        self.scalers = {}
        for name in {block.series for block in self.blocks}:
            method = "asinh" if self._is_market(name) else "standard"
            values = train.past[:, :, train.past_names.index(name)]
            self.scalers[name] = SeriesScaler.fit(method, values)
        self.target_scaler = SeriesScaler.fit("asinh", train.target)
        raw = self._design(train)
        finite = np.isfinite(raw)
        self.keep_columns = finite.sum(axis=0) >= 2
        raw = raw[:, self.keep_columns]
        self.medians = np.nanmedian(raw, axis=0)
        filled = np.where(np.isfinite(raw), raw, self.medians)
        spread = filled.std(axis=0)
        informative = spread > 0
        self.keep_columns[np.flatnonzero(self.keep_columns)[~informative]] = (
            False
        )
        self.medians = self.medians[informative]
        self.column_mean = filled[:, informative].mean(axis=0)
        self.column_scale = spread[informative]
        design = self._prepare(raw[:, informative])
        target = self.target_scaler.transform(train.target.astype(float))
        self.target_range = np.array(
            [np.nanmin(target), np.nanmax(target)], dtype=float
        )
        slots = train.slots_per_day
        self.coefficients = np.zeros((slots, design.shape[1]))
        self.intercepts = np.full(slots, np.nan)
        self.fitted_slots = np.zeros(slots, dtype=bool)
        window = np.flatnonzero(train.target_window)
        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._fit_slot)(design, target[:, slot]) for slot in window
        )
        selected = []
        for slot, result in zip(window, results, strict=True):
            if result is None:
                continue
            self.coefficients[slot], self.intercepts[slot] = result
            self.fitted_slots[slot] = True
            selected.append(int(np.count_nonzero(result[0])))
        if not self.fitted_slots.any():
            raise ModelError("LEAR could not fit any delivery slot.")
        return {
            "features": int(design.shape[1]),
            "training_days": len(train),
            "mean_selected_features": float(np.mean(selected)),
        }

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast every slot with its LASSO model.

        Transformed forecasts are clipped to the range of the
        transformed training targets, which prevents the inverse
        transform from amplifying extrapolation into implausible prices.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the forecaster is not fitted.
        """
        if not self.fitted_slots.any():
            raise ModelError("LEAR must be fitted before predicting.")
        design = self._prepare(self._design(samples)[:, self.keep_columns])
        scaled = design @ self.coefficients.T + self.intercepts
        scaled = np.clip(scaled, self.target_range[0], self.target_range[1])
        scaled[:, ~self.fitted_slots] = np.nan
        forecast = self.target_scaler.inverse(scaled)
        return self.mask_window(forecast, samples)

    def save_state(self, directory: Path) -> None:
        """Store coefficients and preprocessing parameters.

        Args:
            directory: Target directory.
        """
        np.savez(
            directory / "lear.npz",
            keep_columns=self.keep_columns,
            medians=self.medians,
            column_mean=self.column_mean,
            column_scale=self.column_scale,
            target_range=self.target_range,
            coefficients=self.coefficients,
            intercepts=self.intercepts,
            fitted_slots=self.fitted_slots,
        )
        write_json(
            directory / "lear.json",
            {
                "blocks": [[b.series, b.days_back] for b in self.blocks],
                "scalers": {k: v.to_dict() for k, v in self.scalers.items()},
                "target_scaler": self.target_scaler.to_dict(),
            },
        )

    def load_state(self, directory: Path) -> None:
        """Restore coefficients and preprocessing parameters.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        arrays = np.load(directory / "lear.npz", allow_pickle=False)
        self.keep_columns = arrays["keep_columns"]
        self.medians = arrays["medians"]
        self.column_mean = arrays["column_mean"]
        self.column_scale = arrays["column_scale"]
        self.target_range = arrays["target_range"]
        self.coefficients = arrays["coefficients"]
        self.intercepts = arrays["intercepts"]
        self.fitted_slots = arrays["fitted_slots"]
        meta = read_json(directory / "lear.json")
        self.blocks = [_Block(str(s), int(d)) for s, d in meta["blocks"]]
        self.scalers = {
            k: SeriesScaler.from_dict(v) for k, v in meta["scalers"].items()
        }
        self.target_scaler = SeriesScaler.from_dict(meta["target_scaler"])
