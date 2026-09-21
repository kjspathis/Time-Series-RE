"""Training with validation, early stopping and best-state restore."""

import copy
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import nn
from torch.utils.data import DataLoader

from tsre.config import TrainConfig
from tsre.errors import ConfigError, ModelError
from tsre.training.tracking import Tracker

logger = logging.getLogger(__name__)


class LossNetwork(Protocol):
    """Network interface required by the trainer."""

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the training loss of a batch.

        Args:
            batch: Batch tensors on the training device.

        Returns:
            Scalar loss.
        """


@dataclass
class TrainingHistory:
    """Outcome of a training run.

    Attributes:
        epochs: Per-epoch losses and learning rates.
        best_epoch: Epoch with the lowest monitored loss.
        best_loss: Lowest monitored loss.
        stopped_early: Whether early stopping ended training.
    """

    epochs: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = -1
    best_loss: float = math.inf
    stopped_early: bool = False

    def summary(self) -> dict[str, Any]:
        """Summarise the run.

        Returns:
            Plain dictionary without the per-epoch rows.
        """
        return {
            "epochs_run": len(self.epochs),
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
            "stopped_early": self.stopped_early,
        }


def build_optimizer(
    parameters: Any, config: TrainConfig
) -> torch.optim.Optimizer:
    """Create the configured optimiser.

    Args:
        parameters: Trainable parameters.
        config: Training settings.

    Returns:
        The optimiser.

    Raises:
        ConfigError: If the optimiser name is unknown.
    """
    if config.optimizer == "adam":
        return torch.optim.Adam(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ConfigError(f"Unknown optimizer '{config.optimizer}'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainConfig
) -> Any:
    """Create the configured learning rate scheduler.

    Args:
        optimizer: Optimiser to schedule.
        config: Training settings. Scheduler parameters are passed
            to the PyTorch scheduler as keyword arguments.

    Returns:
        The scheduler or ``None``.

    Raises:
        ConfigError: If the scheduler or its parameters are invalid.
    """
    name = config.scheduler.name
    params = dict(config.scheduler.params)
    schedulers = torch.optim.lr_scheduler
    try:
        if name == "none":
            return None
        if name == "step":
            params.setdefault("step_size", 30)
            return schedulers.StepLR(optimizer, **params)
        if name == "multistep":
            params.setdefault("milestones", [100, 200])
            return schedulers.MultiStepLR(optimizer, **params)
        if name == "cosine":
            params.setdefault("T_max", config.epochs)
            return schedulers.CosineAnnealingLR(optimizer, **params)
        if name == "plateau":
            params.setdefault("factor", 0.5)
            params.setdefault(
                "patience", max(1, config.early_stopping.patience // 3)
            )
            return schedulers.ReduceLROnPlateau(optimizer, **params)
    except TypeError as error:
        raise ConfigError(f"Invalid scheduler parameters: {error}") from error
    raise ConfigError(f"Unknown scheduler '{name}'.")


class Trainer:
    """Fit a network with validation based early stopping."""

    def __init__(
        self,
        config: TrainConfig,
        device: torch.device,
        tracker: Tracker | None = None,
        label: str = "",
    ) -> None:
        """Create the trainer.

        Args:
            config: Training settings.
            device: Training device.
            tracker: Optional experiment tracker.
            label: Prefix of tracked metric names.
        """
        self.config = config
        self.device = device
        self.tracker = tracker
        self.label = label

    def _to_device(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Move a batch to the training device.

        Args:
            batch: Batch tensors.

        Returns:
            Batch tensors on the training device.
        """
        return {key: value.to(self.device) for key, value in batch.items()}

    def _run_epoch(
        self,
        network: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None,
    ) -> float:
        """Run one pass over a loader.

        Args:
            network: Network providing ``loss``.
            loader: Batches to process.
            optimizer: Optimiser for training passes, ``None`` for
                evaluation passes.

        Returns:
            Sample weighted mean loss.

        Raises:
            ModelError: If the loss becomes non-finite.
        """
        training = optimizer is not None
        network.train(training)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for batch in loader:
                batch = self._to_device(batch)
                loss = network.loss(batch)
                if not torch.isfinite(loss):
                    raise ModelError(
                        "Training diverged: the loss is not finite. Lower the "
                        "learning rate or check the input scaling."
                    )
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.config.grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(
                            network.parameters(), self.config.grad_clip_norm
                        )
                    optimizer.step()
                size = len(next(iter(batch.values())))
                total += float(loss.detach()) * size
                count += size
        return total / max(count, 1)

    def fit(
        self,
        network: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader | None,
    ) -> TrainingHistory:
        """Train until early stopping or the epoch limit.

        The network is left with the weights of the best epoch.

        Args:
            network: Network providing ``loss``.
            train_loader: Training batches.
            valid_loader: Validation batches. The training loss is
                monitored instead when ``None``.

        Returns:
            The training history.

        Raises:
            ModelError: If there are no trainable parameters.
        """
        network.to(self.device)
        parameters = [p for p in network.parameters() if p.requires_grad]
        if not parameters:
            raise ModelError("The network has no trainable parameters.")
        if valid_loader is None:
            logger.warning(
                "No validation samples; early stopping monitors the "
                "training loss."
            )
        optimizer = build_optimizer(parameters, self.config)
        scheduler = build_scheduler(optimizer, self.config)
        history = TrainingHistory()
        best_state = copy.deepcopy(network.state_dict())
        stale = 0
        stopping = self.config.early_stopping
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_epoch(network, train_loader, optimizer)
            if valid_loader is not None:
                valid_loss = self._run_epoch(network, valid_loader, None)
            else:
                valid_loss = train_loss
            learning_rate = optimizer.param_groups[0]["lr"]
            if isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(valid_loss)
            elif scheduler is not None:
                scheduler.step()
            row = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "learning_rate": learning_rate,
            }
            history.epochs.append(row)
            if self.tracker is not None:
                self.tracker.log(row, prefix=self.label)
            if valid_loss < history.best_loss - stopping.min_delta:
                history.best_loss = valid_loss
                history.best_epoch = epoch
                best_state = copy.deepcopy(network.state_dict())
                stale = 0
            else:
                stale += 1
            if epoch == 1 or epoch % self.config.log_every_epochs == 0:
                logger.info(
                    "%sepoch %d: train %.5f valid %.5f lr %.2e",
                    self.label,
                    epoch,
                    train_loss,
                    valid_loss,
                    learning_rate,
                )
            if stale >= stopping.patience:
                history.stopped_early = True
                logger.info(
                    "%searly stopping at epoch %d, best epoch %d (%.5f)",
                    self.label,
                    epoch,
                    history.best_epoch,
                    history.best_loss,
                )
                break
        network.load_state_dict(best_state)
        return history
