"""Reproducibility, device selection and run metadata helpers."""

import importlib.metadata
import json
import logging
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tsre.errors import ConfigError

logger = logging.getLogger(__name__)

MAX_RUN_DIRECTORY_ATTEMPTS = 50
TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "transformers",
    "timesfm",
    "datasets",
    "optuna",
    "wandb",
)


def set_seed(seed: int) -> None:
    """Seed every random number generator used by the package.

    Args:
        seed: Seed value shared by Python, NumPy and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    """Translate a device name from the configuration into a device.

    Args:
        name: ``"auto"``, ``"cpu"``, ``"mps"``, ``"cuda"`` or
            ``"cuda:<index>"``. ``"auto"`` selects CUDA when present
            and falls back to the CPU.

    Returns:
        The selected PyTorch device.

    Raises:
        ConfigError: If the requested accelerator is not available.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ConfigError(f"Device '{name}' requested but CUDA is missing.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("Device 'mps' requested but MPS is unavailable.")
    return torch.device(name)


def git_revision(repository: Path) -> str | None:
    """Return the current commit hash with a dirty marker if applicable.

    Args:
        repository: Directory inside the git work tree.

    Returns:
        The short commit hash, suffixed with ``-dirty`` when there are
        uncommitted changes, or ``None`` outside a git repository.
    """
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{revision}-dirty" if status else revision


def package_versions() -> dict[str, str | None]:
    """Collect installed versions of the packages that affect results.

    Returns:
        Mapping of package name to version, or ``None`` if missing.
    """
    versions: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def create_run_directory(output_dir: Path, experiment: str) -> Path:
    """Create a unique directory for the artifacts of one run.

    Args:
        output_dir: Parent directory that holds all runs.
        experiment: Experiment name used as a directory suffix.

    Returns:
        Path of the newly created run directory.

    Raises:
        ConfigError: If no unique directory name is free.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(MAX_RUN_DIRECTORY_ATTEMPTS):
        suffix = "" if attempt == 0 else f"-{attempt}"
        run_dir = output_dir / f"{stamp}_{experiment}{suffix}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise ConfigError(f"Cannot create a unique run directory in {output_dir}.")


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON document with stable formatting.

    Args:
        path: Destination file.
        payload: JSON serialisable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def read_json(path: Path) -> Any:
    """Read a JSON document.

    Args:
        path: File to read.

    Returns:
        The decoded JSON object.
    """
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def environment_metadata(repository: Path) -> dict[str, Any]:
    """Describe the software environment of a run.

    Args:
        repository: Directory inside the git work tree.

    Returns:
        Git revision, Python version, platform and package versions.
    """
    return {
        "git_revision": git_revision(repository),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "created_utc": datetime.now(UTC).isoformat(),
    }
