"""Transformer encoder over daily tokens.

Each past delivery day becomes one token built from its full profile of
every input series, following the daily "word" idea of transformer
models for electricity price forecasting. An additional token encodes
the series published for the delivery day. The encoder output of that
token is mapped to the full daily forecast.
"""

from typing import Any

import torch
from torch import nn

from tsre.models.networks.base import ForecastNetwork, NetworkSpec, pop_params

DEFAULTS: dict[str, Any] = {
    "d_model": 64,
    "num_heads": 4,
    "num_layers": 3,
    "dim_feedforward": 128,
    "dropout": 0.1,
    "activation": "gelu",
    "norm_first": True,
}


class DailyTransformerNetwork(ForecastNetwork):
    """Transformer encoder with one token per delivery day.

    Submodules ``day_embedding``, ``target_day_embedding``,
    ``encoder`` and ``head`` can be frozen individually.
    """

    def __init__(
        self,
        spec: NetworkSpec,
        loss_name: str = "mae",
        huber_delta: float = 1.0,
        **params: Any,
    ) -> None:
        """Build the layers.

        Args:
            spec: Input and output dimensions.
            loss_name: Point forecast loss.
            huber_delta: Threshold of the Huber loss.
            **params: Overrides of :data:`DEFAULTS`.
        """
        super().__init__(spec, loss_name, huber_delta)
        settings = pop_params(params, DEFAULTS)
        d_model = settings["d_model"]
        slots = spec.slots_per_day
        self.day_embedding = nn.Linear(2 * spec.past_features * slots, d_model)
        future_width = 2 * spec.future_features * slots
        self.target_day_embedding = nn.Linear(max(future_width, 1), d_model)
        self.position = nn.Parameter(
            torch.zeros(1, spec.lookback_days + 1, d_model)
        )
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            settings["num_heads"],
            settings["dim_feedforward"],
            settings["dropout"],
            activation=settings["activation"],
            batch_first=True,
            norm_first=settings["norm_first"],
        )
        self.encoder = nn.TransformerEncoder(
            layer, settings["num_layers"], enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, settings["dim_feedforward"]),
            nn.GELU(),
            nn.Dropout(settings["dropout"]),
            nn.Linear(settings["dim_feedforward"], slots),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute point forecasts in scaled target units.

        Args:
            batch: Batch tensors.

        Returns:
            Tensor of shape ``(batch, slots)``.
        """
        size = batch["past"].shape[0]
        days = self.spec.lookback_days
        past = torch.cat([batch["past"], batch["past_mask"]], dim=-1)
        day_tokens = self.day_embedding(past.reshape(size, days, -1))
        future = torch.cat([batch["future"], batch["future_mask"]], dim=-1)
        future = future.reshape(size, -1)
        if future.shape[1] == 0:
            future = torch.zeros(size, 1, device=past.device)
        target_token = self.target_day_embedding(future).unsqueeze(1)
        tokens = torch.cat([day_tokens, target_token], dim=1) + self.position
        encoded = self.encoder(tokens)
        return self.head(encoded[:, -1])
