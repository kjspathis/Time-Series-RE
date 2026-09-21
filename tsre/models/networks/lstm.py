"""LSTM encoder with a per-slot decoder for the delivery day."""

from typing import Any

import torch
from torch import nn

from tsre.models.networks.base import ForecastNetwork, NetworkSpec, pop_params

DEFAULTS: dict[str, Any] = {
    "embedding_size": 32,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "slot_embedding_size": 8,
    "head_hidden_size": 64,
}


class LSTMNetwork(ForecastNetwork):
    """Encode the lookback window and decode every delivery slot.

    The past block and its observation mask are projected and encoded
    by a stacked LSTM. Every slot of the delivery day is decoded from
    the final hidden state, a learned slot embedding and the values of
    the future block at that slot, which lets same-day published
    series such as the day-ahead price inform intraday forecasts.

    Submodules ``input_projection``, ``encoder``, ``slot_embedding``,
    ``future_projection`` and ``head`` can be frozen individually.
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
        embedding = settings["embedding_size"]
        hidden = settings["hidden_size"]
        layers = settings["num_layers"]
        dropout = settings["dropout"]
        self.input_projection = nn.Sequential(
            nn.Linear(2 * spec.past_features, embedding), nn.GELU()
        )
        self.encoder = nn.LSTM(
            embedding,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.slot_embedding = nn.Embedding(
            spec.slots_per_day, settings["slot_embedding_size"]
        )
        self.future_projection = nn.Sequential(
            nn.Linear(
                2 * spec.future_features + settings["slot_embedding_size"],
                embedding,
            ),
            nn.GELU(),
        )
        head_hidden = settings["head_hidden_size"]
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + embedding),
            nn.Linear(hidden + embedding, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute point forecasts in scaled target units.

        Args:
            batch: Batch tensors.

        Returns:
            Tensor of shape ``(batch, slots)``.
        """
        past = torch.cat([batch["past"], batch["past_mask"]], dim=-1)
        _, (hidden, _) = self.encoder(self.input_projection(past))
        state = self.dropout(hidden[-1])
        size = past.shape[0]
        slots = self.spec.slots_per_day
        slot_ids = torch.arange(slots, device=past.device)
        slot_features = self.slot_embedding(slot_ids).expand(size, slots, -1)
        future = torch.cat(
            [batch["future"], batch["future_mask"], slot_features], dim=-1
        )
        decoded = self.future_projection(future)
        context = state.unsqueeze(1).expand(size, slots, -1)
        return self.head(torch.cat([context, decoded], dim=-1)).squeeze(-1)
