"""Experiment tracking with optional Weights & Biases logging."""

import logging
import os
from pathlib import Path
from typing import Any

from tsre.config import WandbConfig
from tsre.errors import DependencyError

logger = logging.getLogger(__name__)


class Tracker:
    """Forward metrics to Weights & Biases when enabled.

    Credentials are taken from the ``WANDB_API_KEY`` environment
    variable or an existing ``wandb login``. Without credentials an
    online run falls back to offline mode instead of prompting.
    """

    def __init__(
        self,
        settings: WandbConfig,
        run_name: str,
        run_dir: Path | None,
        run_config: dict[str, Any],
    ) -> None:
        """Start tracking.

        Args:
            settings: Weights & Biases settings.
            run_name: Default run name.
            run_dir: Directory for local tracking files.
            run_config: Configuration logged with the run.

        Raises:
            DependencyError: If tracking is enabled without ``wandb``.
        """
        self.run: Any = None
        if not settings.enabled or settings.mode == "disabled":
            return
        try:
            import wandb
        except ImportError as error:
            raise DependencyError(
                "Tracking requires the 'tracking' extra: "
                "pip install 'tsre[tracking]'."
            ) from error
        mode = settings.mode
        has_netrc = (Path.home() / ".netrc").is_file()
        if (
            mode == "online"
            and not os.environ.get("WANDB_API_KEY")
            and not has_netrc
        ):
            logger.warning(
                "WANDB_API_KEY is not set; logging Weights & Biases offline."
            )
            mode = "offline"
        self.run = wandb.init(
            project=settings.project,
            entity=settings.entity,
            name=settings.run_name or run_name,
            mode=mode,
            dir=str(run_dir) if run_dir else None,
            config=run_config,
            reinit="finish_previous",
        )

    def log(self, metrics: dict[str, Any], prefix: str = "") -> None:
        """Log scalar metrics.

        Args:
            metrics: Metric values by name.
            prefix: Prefix added to every metric name.
        """
        if self.run is None:
            return
        self.run.log(
            {f"{prefix}{key}": value for key, value in metrics.items()}
        )

    def summary(self, values: dict[str, Any]) -> None:
        """Store final values in the run summary.

        Args:
            values: Summary values by name.
        """
        if self.run is None:
            return
        for key, value in values.items():
            self.run.summary[key] = value

    def finish(self) -> None:
        """Close the tracking run."""
        if self.run is not None:
            self.run.finish()
            self.run = None
