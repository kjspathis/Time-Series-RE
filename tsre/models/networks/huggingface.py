"""Informer, Autoformer, Time Series Transformer from ``transformers``.

The Hugging Face models are probabilistic encoder-decoder transformers
that forecast the continuation of a univariate series. The adapter
feeds the target history as ``past_values`` and every column of the
future block, which contains the series published for the delivery day
and the calendar features, as time features over the lookback window
and the delivery day. A relative position feature is always appended.

Their own input scaling is disabled by default because the pipeline
already scales the target; scaling twice made these models unstable on
spiky market prices.
Training minimises the negative log-likelihood on observed target
slots, point forecasts are the median of sampled trajectories.
"""

from typing import Any

import torch

from tsre.errors import ConfigError, DependencyError, ModelError
from tsre.models.networks.base import ForecastNetwork, NetworkSpec, pop_params

DEFAULTS: dict[str, Any] = {
    "d_model": 32,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "attention_heads": 2,
    "ffn_dim": 64,
    "dropout": 0.1,
    "lags_sequence": [1, 2, 3, 4, 5, 6, 7],
    "distribution_output": "student_t",
    "scaling": False,
    "num_parallel_samples": 50,
    "config_overrides": {},
}

ARCHITECTURES = {
    "informer": ("InformerConfig", "InformerForPrediction"),
    "autoformer": ("AutoformerConfig", "AutoformerForPrediction"),
    "time_series_transformer": (
        "TimeSeriesTransformerConfig",
        "TimeSeriesTransformerForPrediction",
    ),
}


class HuggingFaceNetwork(ForecastNetwork):
    """Adapter around a ``transformers`` time series prediction model.

    The wrapped model is available as the ``model`` submodule.
    """

    def __init__(
        self,
        spec: NetworkSpec,
        architecture: str,
        loss_name: str = "mae",
        huber_delta: float = 1.0,
        **params: Any,
    ) -> None:
        """Build the wrapped model.

        Args:
            spec: Input and output dimensions.
            architecture: ``"informer"``, ``"autoformer"`` or
                ``"time_series_transformer"``.
            loss_name: Unused, the models train on the likelihood.
            huber_delta: Unused.
            **params: Overrides of :data:`DEFAULTS`.

        Raises:
            ConfigError: If the architecture or lags are invalid.
            DependencyError: If ``transformers`` is not installed.
        """
        super().__init__(spec, loss_name, huber_delta)
        if architecture not in ARCHITECTURES:
            raise ConfigError(f"Unknown Hugging Face model '{architecture}'.")
        try:
            import transformers
        except ImportError as error:
            raise DependencyError(
                "Hugging Face models require the 'hf' extra: "
                "pip install 'tsre[hf]'."
            ) from error
        settings = pop_params(params, DEFAULTS)
        lags = [int(lag) for lag in settings["lags_sequence"]]
        context_length = spec.past_steps - max(lags)
        if context_length < 1:
            raise ConfigError(
                "The lookback window is shorter than the largest lag; "
                "increase 'data.lookback_days' or reduce 'lags_sequence'."
            )
        self.architecture = architecture
        self.time_feature_count = spec.future_features + 1
        self.num_parallel_samples = int(settings["num_parallel_samples"])
        config_name, model_name = ARCHITECTURES[architecture]
        arguments = {
            "prediction_length": spec.slots_per_day,
            "context_length": context_length,
            "input_size": 1,
            "lags_sequence": lags,
            "num_time_features": self.time_feature_count,
            "d_model": settings["d_model"],
            "encoder_layers": settings["encoder_layers"],
            "decoder_layers": settings["decoder_layers"],
            "encoder_attention_heads": settings["attention_heads"],
            "decoder_attention_heads": settings["attention_heads"],
            "encoder_ffn_dim": settings["ffn_dim"],
            "decoder_ffn_dim": settings["ffn_dim"],
            "dropout": settings["dropout"],
            "distribution_output": settings["distribution_output"],
            "scaling": settings["scaling"],
            "num_parallel_samples": self.num_parallel_samples,
        }
        if architecture == "autoformer":
            arguments["label_length"] = min(context_length, spec.slots_per_day)
        arguments.update(settings["config_overrides"])
        try:
            config = getattr(transformers, config_name)(**arguments)
            self.model = getattr(transformers, model_name)(config)
        except Exception as error:
            raise ModelError(
                f"Cannot build the {architecture} model: {error}"
            ) from error
        steps = spec.past_steps + spec.slots_per_day
        self.register_buffer(
            "age", torch.arange(steps, dtype=torch.float32) / steps
        )

    def _inputs(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Translate a batch into Hugging Face model arguments.

        Args:
            batch: Batch tensors.

        Returns:
            Keyword arguments shared by training and generation.
        """
        spec = self.spec
        size = batch["past"].shape[0]
        steps = spec.past_steps
        index = list(spec.future_in_past)
        past_known = batch["past"][:, :, index]
        age = self.age.to(batch["past"].dtype)
        past_age = age[:steps].expand(size, steps).unsqueeze(-1)
        future_age = age[steps:].expand(size, spec.slots_per_day).unsqueeze(-1)
        return {
            "past_values": batch["past"][:, :, spec.target_past_index],
            "past_observed_mask": batch["past_mask"][
                :, :, spec.target_past_index
            ],
            "past_time_features": torch.cat([past_known, past_age], dim=-1),
            "future_time_features": torch.cat(
                [batch["future"], future_age], dim=-1
            ),
        }

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Negative log-likelihood of the observed target slots.

        Args:
            batch: Batch tensors.

        Returns:
            Scalar loss.
        """
        output = self.model(
            **self._inputs(batch),
            future_values=batch["target"],
            future_observed_mask=batch["target_mask"],
        )
        return output.loss

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Median of sampled trajectories in scaled target units.

        Args:
            batch: Batch tensors.

        Returns:
            Tensor of shape ``(batch, slots)``.
        """
        inputs = self._inputs(batch)
        generated = self.model.generate(
            past_values=inputs["past_values"],
            past_time_features=inputs["past_time_features"],
            future_time_features=inputs["future_time_features"],
            past_observed_mask=inputs["past_observed_mask"],
        )
        return generated.sequences.median(dim=1).values
