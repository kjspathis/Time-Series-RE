"""Exception hierarchy used across the package."""


class TSREError(Exception):
    """Base class for all errors raised deliberately by the package."""


class ConfigError(TSREError):
    """Raised when a configuration file or override is invalid."""


class DataError(TSREError):
    """Raised when input data is missing, malformed or inconsistent."""


class DataAvailabilityError(DataError):
    """Raised when data required at issuance time is not available."""


class ModelError(TSREError):
    """Raised when a model cannot be built, trained or restored."""


class DependencyError(TSREError):
    """Raised when an optional third-party dependency is missing."""
