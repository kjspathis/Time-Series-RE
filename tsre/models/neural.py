"""Forecaster that trains a PyTorch network on scaled samples."""

import logging
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tsre.data.samples import SampleSet
from tsre.data.scaling import SampleScaler
from tsre.errors import ConfigError, ModelError
from tsre.models.base import ForecastContext, Forecaster
from tsre.models.networks import daily_transformer, huggingface, lstm
from tsre.models.networks.base import ForecastNetwork, NetworkSpec, pop_params
from tsre.models.networks.daily_transformer import DailyTransformerNetwork
from tsre.models.networks.huggingface import HuggingFaceNetwork
from tsre.models.networks.lstm import LSTMNetwork
from tsre.training.trainer import Trainer, TrainingHistory
from tsre.utils.runtime import read_json, set_seed, write_json

logger = logging.getLogger(__name__)

NETWORKS: dict[str, Any] = {
    "lstm": LSTMNetwork,
    "daily_transformer": DailyTransformerNetwork,
    "informer": partial(HuggingFaceNetwork, architecture="informer"),
    "autoformer": partial(HuggingFaceNetwork, architecture="autoformer"),
    "time_series_transformer": partial(
        HuggingFaceNetwork, architecture="time_series_transformer"
    ),
}
NETWORK_DEFAULTS: dict[str, dict[str, Any]] = {
    "lstm": lstm.DEFAULTS,
    "daily_transformer": daily_transformer.DEFAULTS,
    "informer": huggingface.DEFAULTS,
    "autoformer": huggingface.DEFAULTS,
    "time_series_transformer": huggingface.DEFAULTS,
}
STATE_FILE = "network.pt"
META_FILE = "network.json"


class BatchDataset(Dataset):
    """Dataset over a dictionary of aligned tensors."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        """Store the tensors.

        Args:
            tensors: Tensors sharing their first dimension.
        """
        self.tensors = tensors
        self.length = len(next(iter(tensors.values())))

    def __len__(self) -> int:
        """Number of samples."""
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one sample.

        Args:
            index: Sample position.

        Returns:
            Tensors of the sample.
        """
        return {key: value[index] for key, value in self.tensors.items()}


def load_matching_weights(
    network: torch.nn.Module, state: dict[str, torch.Tensor]
) -> tuple[list[str], list[str]]:
    """Copy weights whose names and shapes match.

    Args:
        network: Network to initialise.
        state: Source state dictionary.

    Returns:
        Names of copied and of skipped parameters.
    """
    own = network.state_dict()
    loaded = [
        name
        for name, value in state.items()
        if name in own and own[name].shape == value.shape
    ]
    skipped = sorted(set(own) - set(loaded))
    own.update({name: state[name] for name in loaded})
    network.load_state_dict(own)
    return loaded, skipped


def resolve_weights_file(location: Path) -> Path:
    """Find the network weights inside a run, model or file path.

    Args:
        location: Run directory, model directory or weights file.

    Returns:
        Path of the weights file.

    Raises:
        ModelError: If no weights file exists.
    """
    candidates = [
        location,
        location / STATE_FILE,
        location / "model" / STATE_FILE,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ModelError(f"No network weights found at {location}.")


class NeuralForecaster(Forecaster):
    """Train and apply a neural network architecture."""

    name = "neural"
    uses_validation = True

    def __init__(
        self,
        context: ForecastContext,
        architecture: str,
        **network_params: Any,
    ) -> None:
        """Create the forecaster.

        Args:
            context: Shared resources.
            architecture: Key of :data:`NETWORKS`.
            **network_params: Architecture parameters.

        Raises:
            ConfigError: If the architecture is unknown.
        """
        if architecture not in NETWORKS:
            raise ConfigError(
                f"Unknown architecture '{architecture}'. "
                f"Choose from {sorted(NETWORKS)}."
            )
        pop_params(network_params, NETWORK_DEFAULTS[architecture])
        super().__init__(context, architecture=architecture, **network_params)
        self.architecture = architecture
        self.network_params = network_params
        self.network: ForecastNetwork | None = None
        self.spec: NetworkSpec | None = None
        self.scaler: SampleScaler | None = None
        self.history = TrainingHistory()

    def _build_network(self, spec: NetworkSpec) -> ForecastNetwork:
        """Instantiate the configured network.

        Args:
            spec: Input and output dimensions.

        Returns:
            The network.
        """
        train = self.context.config.train
        return NETWORKS[self.architecture](
            spec,
            loss_name=train.loss,
            huber_delta=train.huber_delta,
            **self.network_params,
        )

    def _tensors(self, samples: SampleSet) -> dict[str, torch.Tensor]:
        """Scale samples and convert them into masked tensors.

        Args:
            samples: Samples to convert.

        Returns:
            Batch tensors, see :class:`ForecastNetwork`.

        Raises:
            ModelError: If the forecaster is not fitted.
        """
        if self.scaler is None:
            raise ModelError("The forecaster must be fitted first.")
        blocks = {
            "past": self.scaler.transform_block(
                samples.past, samples.past_names
            ),
            "future": self.scaler.transform_block(
                samples.future, samples.future_names
            ),
            "target": self.scaler.target.transform(samples.target),
        }
        tensors = {}
        for key, block in blocks.items():
            mask = np.isfinite(block)
            tensors[key] = torch.from_numpy(
                np.where(mask, block, 0.0).astype(np.float32)
            )
            tensors[f"{key}_mask"] = torch.from_numpy(mask.astype(np.float32))
        return tensors

    def _loader(self, samples: SampleSet, shuffle: bool) -> DataLoader:
        """Create a data loader over samples.

        Args:
            samples: Samples to iterate.
            shuffle: Whether batches are shuffled.

        Returns:
            The data loader.
        """
        config = self.context.config
        generator = torch.Generator().manual_seed(config.experiment.seed)
        return DataLoader(
            BatchDataset(self._tensors(samples)),
            batch_size=config.train.batch_size,
            shuffle=shuffle,
            num_workers=config.train.num_workers,
            generator=generator,
        )

    def _initialise(self, network: ForecastNetwork) -> None:
        """Load pretrained weights and freeze submodules if configured.

        Args:
            network: Freshly built network.

        Raises:
            ConfigError: If a submodule to freeze does not exist.
        """
        model = self.context.config.model
        if model.init_from:
            path = resolve_weights_file(
                self.context.config.resolve_path(model.init_from)
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            loaded, skipped = load_matching_weights(network, state)
            logger.info(
                "Initialised %d tensors from %s, %d kept their initial values",
                len(loaded),
                path,
                len(skipped),
            )
        for name in model.freeze_modules:
            module = getattr(network, name, None)
            if not isinstance(module, torch.nn.Module):
                raise ConfigError(f"Cannot freeze unknown submodule '{name}'.")
            for parameter in module.parameters():
                parameter.requires_grad = False

    def fit(
        self, train: SampleSet, valid: SampleSet | None = None
    ) -> dict[str, Any]:
        """Scale the data and train the network.

        Args:
            train: Training samples.
            valid: Validation samples for early stopping.

        Returns:
            Training summary.

        Raises:
            ModelError: If there are no training samples.
        """
        if len(train) == 0:
            raise ModelError("No training samples.")
        config = self.context.config
        set_seed(config.experiment.seed)
        self.scaler = SampleScaler.fit(
            train, config.train.feature_scaling, config.train.target_scaling
        )
        self.spec = NetworkSpec.from_samples(train)
        network = self._build_network(self.spec)
        self._initialise(network)
        self.network = network
        trainer = Trainer(
            config.train,
            self.context.device,
            self.context.tracker,
            label=f"{self.architecture}/",
        )
        valid_loader = (
            self._loader(valid, shuffle=False)
            if valid is not None and len(valid)
            else None
        )
        self.history = trainer.fit(
            network, self._loader(train, True), valid_loader
        )
        parameters = sum(p.numel() for p in network.parameters())
        return {**self.history.summary(), "parameters": int(parameters)}

    def predict(self, samples: SampleSet) -> np.ndarray:
        """Forecast samples with the trained network.

        Args:
            samples: Forecast samples.

        Returns:
            Forecasts in market units.

        Raises:
            ModelError: If the forecaster is not fitted.
        """
        if self.network is None or self.scaler is None:
            raise ModelError("The forecaster must be fitted first.")
        if len(samples) == 0:
            return np.zeros((0, samples.slots_per_day))
        set_seed(self.context.config.experiment.seed)
        device = self.context.device
        self.network.to(device).eval()
        outputs = []
        with torch.no_grad():
            for batch in self._loader(samples, shuffle=False):
                batch = {key: value.to(device) for key, value in batch.items()}
                outputs.append(self.network.predict(batch).float().cpu())
        scaled = torch.cat(outputs).numpy().astype(float)
        return self.mask_window(self.scaler.target.inverse(scaled), samples)

    def save_state(self, directory: Path) -> None:
        """Store weights, dimensions, scalers and training history.

        Args:
            directory: Target directory.

        Raises:
            ModelError: If the forecaster is not fitted.
        """
        if self.network is None or self.spec is None or self.scaler is None:
            raise ModelError("The forecaster must be fitted first.")
        torch.save(self.network.state_dict(), directory / STATE_FILE)
        write_json(
            directory / META_FILE,
            {
                "architecture": self.architecture,
                "spec": self.spec.to_dict(),
                "scaler": self.scaler.to_dict(),
                "history": self.history.epochs,
                "summary": self.history.summary(),
            },
        )

    def load_state(self, directory: Path) -> None:
        """Restore a network saved by :meth:`save_state`.

        Args:
            directory: Directory written by :meth:`save_state`.
        """
        meta = read_json(directory / META_FILE)
        self.spec = NetworkSpec.from_dict(meta["spec"])
        self.scaler = SampleScaler.from_dict(meta["scaler"])
        self.network = self._build_network(self.spec)
        state = torch.load(
            directory / STATE_FILE, map_location="cpu", weights_only=True
        )
        self.network.load_state_dict(state)
        self.network.to(self.context.device).eval()
