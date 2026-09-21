"""Tests of market timing rules and availability lags."""

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import PROJECT_ROOT, make_catalog
from tsre.errors import ConfigError
from tsre.markets import (
    DayOffset,
    availability_lag,
    load_catalog,
    read_availability_matrix,
    verify_availability_matrix,
)

MATRIX = (
    PROJECT_ROOT
    / "assets"
    / "theoretical"
    / "Market_Data_Availability_Matrix.csv"
)


def test_offset_parsing() -> None:
    """Offsets are parsed relative to the delivery day."""
    assert DayOffset.parse("D-1 13:00").total_minutes == -1440 + 780
    assert DayOffset.parse("D 10:30").total_minutes == 630
    assert DayOffset.parse("D+1 01:00").total_minutes == 1440 + 60
    assert str(DayOffset.parse("D-2 07:45")) == "D-2 07:45"


@pytest.mark.parametrize("text", ["D-1 25:00", "tomorrow", "D-1 1:00"])
def test_invalid_offsets_are_rejected(text: str) -> None:
    """Malformed offsets raise configuration errors."""
    with pytest.raises(ConfigError):
        DayOffset.parse(text)


@pytest.mark.parametrize(
    ("issuance", "publication", "lag"),
    [
        ("D-1 11:00", "D-1 13:00", 1),
        ("D-1 14:00", "D-1 13:00", 0),
        ("D 09:00", "D 10:30", 1),
        ("D-1 11:00", "D+1 01:00", 2),
        ("D-1 11:00", "D-1 10:00", 0),
    ],
)
def test_availability_lag(issuance: str, publication: str, lag: int) -> None:
    """Lags follow from comparing issuance and publication moments."""
    assert (
        availability_lag(
            DayOffset.parse(issuance), DayOffset.parse(publication)
        )
        == lag
    )


def test_shipped_catalog_reproduces_the_reference_matrix() -> None:
    """The Greek catalog reproduces the agreed availability matrix."""
    catalog = load_catalog(
        PROJECT_ROOT / "configs" / "markets" / "henex.yaml", PROJECT_ROOT
    )
    matrix = read_availability_matrix(MATRIX)
    assert matrix["DAM"] == {"DAM": 1, "IDA1": 1, "IDA2": 1, "IDA3": 1}
    assert matrix["IDA3"] == {"DAM": 0, "IDA1": 0, "IDA2": 0, "IDA3": 1}
    verify_availability_matrix(catalog, matrix)


def test_contradicting_matrix_is_rejected(tmp_path: Path) -> None:
    """A catalog that allows unpublished data fails to load."""
    matrix = read_availability_matrix(MATRIX)
    matrix["DAM"]["IDA1"] = 0
    with pytest.raises(ConfigError, match="DAM<-IDA1"):
        verify_availability_matrix(make_catalog(), matrix)


def test_non_target_series_cannot_be_forecast() -> None:
    """Series without issuance time are rejected as targets."""
    with pytest.raises(ConfigError, match="cannot be a target"):
        make_catalog().target("res")


@pytest.mark.parametrize(("resolution", "slots"), [(60, 12), (15, 48)])
def test_intraday_auction_three_delivers_the_second_half(
    resolution: int, slots: int
) -> None:
    """IDA3 only covers delivery from 12:00 to midnight."""
    mask = make_catalog().get("IDA3").delivery_mask(resolution)
    assert mask.sum() == slots
    assert not mask[: len(mask) // 2].any()
    assert np.all(mask[len(mask) // 2 :])
