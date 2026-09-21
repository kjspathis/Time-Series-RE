"""Tests of the file, NYISO and UTSD data sources."""

import datetime as dt
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsre.config import FileSourceConfig, NYISOSourceConfig, UTSDSourceConfig
from tsre.data.sources import nyiso, utsd
from tsre.data.sources.files import load_file
from tsre.errors import DataError


def test_spreadsheet_summary_rows_are_dropped(tmp_path: Path) -> None:
    """Footer rows and non-numeric cells are removed and reported."""
    frame = pd.DataFrame(
        {
            "STARTDATE": ["2024-01-01 00:00", "2024-01-01 01:00", "Μέγιστο"],
            "Price": [10.0, "invalid", 99.0],
        }
    )
    path = tmp_path / "data.xlsx"
    frame.to_excel(path, index=False)
    spec = FileSourceConfig(
        path=str(path), timestamp_column="STARTDATE", columns={"Price": "DAM"}
    )
    loaded, report = load_file(spec, path, "UTC", tmp_path / "cache")
    assert list(loaded.columns) == ["DAM"]
    assert len(loaded) == 2
    assert np.isnan(loaded["DAM"].iloc[1])
    assert report["rows_with_invalid_timestamp"] == 1
    assert report["non_numeric_values"] == {"DAM": 1}
    cached, _ = load_file(spec, path, "UTC", tmp_path / "cache")
    pd.testing.assert_frame_equal(cached, loaded)


def test_missing_columns_are_reported(tmp_path: Path) -> None:
    """Configured columns that do not exist raise data errors."""
    path = tmp_path / "data.csv"
    pd.DataFrame({"DateTime": ["2024-01-01"], "DAM": [1.0]}).to_csv(
        path, index=False
    )
    spec = FileSourceConfig(
        path=str(path), timestamp_column="DateTime", columns={"IDA1": "IDA1"}
    )
    with pytest.raises(DataError, match="IDA1"):
        load_file(spec, path, "UTC", None)


def test_timezone_aware_timestamps_become_market_wall_clock(
    tmp_path: Path,
) -> None:
    """UTC timestamps are converted to the market clock."""
    path = tmp_path / "data.csv"
    pd.DataFrame({"t": ["2024-06-01T10:00:00+00:00"], "v": [1.0]}).to_csv(
        path, index=False
    )
    spec = FileSourceConfig(
        path=str(path), timestamp_column="t", columns={"v": "DAM"}
    )
    loaded, _ = load_file(spec, path, "Europe/Brussels", None)
    assert loaded.index[0] == pd.Timestamp("2024-06-01 12:00")


def _zonal_csv(day: str, zone_price: float) -> bytes:
    """Create a NYISO zonal price CSV.

    Args:
        day: Day in ``MM/DD/YYYY`` format.
        zone_price: Price of the ``N.Y.C.`` zone.

    Returns:
        CSV content.
    """
    rows = [
        "Time Stamp,Name,PTID,LBMP ($/MWHr),"
        "Marginal Cost Losses ($/MWHr),"
        "Marginal Cost Congestion ($/MWHr)"
    ]
    for hour in range(24):
        rows.append(
            f"{day} {hour:02d}:00,N.Y.C.,61761,{zone_price + hour},0,0"
        )
        rows.append(f"{day} {hour:02d}:00,WEST,61752,1.0,0,0")
    return "\n".join(rows).encode()


def test_nyiso_zonal_prices_are_parsed() -> None:
    """Only the configured zone is extracted."""
    members = [
        (
            "20240101damlbmp_zone.csv",
            pd.read_csv(io.BytesIO(_zonal_csv("01/01/2024", 30.0))),
        )
    ]
    prices = nyiso.parse_zonal_prices(members, "N.Y.C.")
    assert len(prices) == 24
    assert prices.iloc[5] == pytest.approx(35.0)
    with pytest.raises(DataError, match="CAPITL"):
        nyiso.parse_zonal_prices(members, "CAPITL")


def test_nyiso_load_forecast_vintage() -> None:
    """Each delivery day uses the forecast file issued a day earlier."""
    stamps = pd.date_range("2024-01-01", periods=72, freq="h").strftime(
        "%m/%d/%Y %H:%M"
    )
    older = pd.DataFrame({"Time Stamp": stamps, "N.Y.C.": np.arange(72.0)})
    newer = pd.DataFrame(
        {"Time Stamp": stamps[24:], "N.Y.C.": np.arange(48.0) + 1000}
    )
    members = [("20240101isolf.csv", older), ("20240102isolf.csv", newer)]
    load = nyiso.parse_load_forecast(members, "N.Y.C.", 1)
    assert load.index.min() == pd.Timestamp("2024-01-02 00:00")
    assert load.loc["2024-01-02 03:00"] == pytest.approx(27.0)
    assert load.loc["2024-01-03 03:00"] == pytest.approx(1027.0)


def test_nyiso_archives_are_cached_except_open_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closed months are read from the cache, open months refreshed."""
    calls = []

    def fake_download(url: str, destination: Path, timeout: float) -> None:
        """Write an archive instead of downloading it."""
        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w") as bundle:
            bundle.writestr(
                "20240101damlbmp_zone.csv", _zonal_csv("01/01/2024", 1.0)
            )

    monkeypatch.setattr(nyiso, "_download", fake_download)
    settings = NYISOSourceConfig(
        start_date="2024-01-01", end_date="2024-01-31"
    )
    today = dt.date(2024, 1, 15)
    nyiso.fetch_archive(
        "damlbmp", dt.date(2023, 12, 1), settings, tmp_path, today
    )
    nyiso.fetch_archive(
        "damlbmp", dt.date(2023, 12, 1), settings, tmp_path, today
    )
    nyiso.fetch_archive(
        "damlbmp", dt.date(2024, 1, 1), settings, tmp_path, today
    )
    nyiso.fetch_archive(
        "damlbmp", dt.date(2024, 1, 1), settings, tmp_path, today
    )
    assert len(calls) == 3
    assert nyiso.month_starts(dt.date(2024, 1, 20), dt.date(2024, 3, 2)) == [
        dt.date(2024, 1, 1),
        dt.date(2024, 2, 1),
        dt.date(2024, 3, 1),
    ]


def test_utsd_blocks_use_training_statistics() -> None:
    """Series are standardised on their training part and blocked."""
    values = np.concatenate([np.arange(5.0), np.ones(240), np.full(48, 100.0)])
    series = utsd.blocks_from_values("Energy_1", values, 24, 0.2)
    assert series.grid.values.shape == (12, 24, 1)
    assert series.train_blocks == 10
    assert series.grid.resolution_minutes == 60
    assert np.allclose(series.grid.values[:10], 0.0)
    assert (
        utsd.shard_filename("UTSD-1G", 3, 80)
        == "UTSD-1G/data-00003-of-00080.arrow"
    )


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("TSRE_NETWORK_TESTS"), reason="network tests disabled"
)
def test_nyiso_download(tmp_path: Path) -> None:
    """One month of NYISO data downloads and parses."""
    settings = NYISOSourceConfig(
        start_date="2024-11-01", end_date="2024-11-30", cache_dir=str(tmp_path)
    )
    frames, report = nyiso.load_nyiso_frames(
        settings, lambda value: Path(value)
    )
    assert report["rows"]["DAM"] >= 24 * 30
    assert {frame.columns[0] for frame in frames} == {
        "DAM",
        "RT",
        "LOAD_FORECAST",
    }


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("TSRE_NETWORK_TESTS"), reason="network tests disabled"
)
def test_utsd_download(tmp_path: Path) -> None:
    """A UTSD shard downloads and yields blocked series."""
    settings = UTSDSourceConfig(
        shards=[0], max_series=5, cache_dir=str(tmp_path)
    )
    series, report = utsd.load_utsd_series(
        settings, lambda value: Path(value), 9
    )
    assert report["series"] == 5
    assert series[0].grid.slots_per_day == 24
