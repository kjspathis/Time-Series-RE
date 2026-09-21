"""Data quality checks of a delivery day grid."""

from typing import Any

import numpy as np

from tsre.markets import MarketCatalog
from tsre.timegrid import DailyGrid

MAX_LISTED_DAYS = 30


def quality_report(grid: DailyGrid, catalog: MarketCatalog) -> dict[str, Any]:
    """Describe coverage, gaps and implausible values of every series.

    Args:
        grid: Grid to inspect.
        catalog: Market catalog with delivery windows and price limits.

    Returns:
        Per-series statistics.
    """
    dates = grid.dates
    series_reports = {}
    for position, name in enumerate(grid.series):
        spec = catalog.get(name)
        window = spec.delivery_mask(grid.resolution_minutes)
        values = grid.values[:, window, position]
        observed = np.isfinite(values)
        observed_days = np.flatnonzero(observed.any(axis=1))
        if len(observed_days) == 0:
            series_reports[name] = {"observed": False}
            continue
        first, last = observed_days[0], observed_days[-1]
        span = observed[first : last + 1]
        empty_days = first + np.flatnonzero(~span.any(axis=1))
        partial_days = first + np.flatnonzero(
            span.any(axis=1) & ~span.all(axis=1)
        )
        finite = values[observed]
        entry: dict[str, Any] = {
            "observed": True,
            "first_day": str(dates[first].date()),
            "last_day": str(dates[last].date()),
            "coverage_within_span": float(span.mean()),
            "missing_days": len(empty_days),
            "missing_day_list": [
                str(dates[day].date()) for day in empty_days[:MAX_LISTED_DAYS]
            ],
            "partially_missing_days": len(partial_days),
            "dst_interpolated_slots": int(
                grid.interpolated[:, :, position].sum()
            ),
            "min": float(finite.min()),
            "mean": float(finite.mean()),
            "max": float(finite.max()),
            "negative_values": int((finite < 0).sum()),
        }
        if spec.price_bounds is not None:
            low, high = spec.price_bounds
            entry["outside_price_bounds"] = int(
                ((finite < low) | (finite > high)).sum()
            )
        series_reports[name] = entry
    return {
        "first_day": str(grid.start),
        "last_day": str(grid.end),
        "resolution_minutes": grid.resolution_minutes,
        "timezone": grid.timezone,
        "series": series_reports,
    }


def quality_markdown(
    report: dict[str, Any], source_report: dict[str, Any]
) -> str:
    """Render a quality report as Markdown.

    Args:
        report: Output of :func:`quality_report`.
        source_report: Source loading report.

    Returns:
        Markdown text.
    """
    lines = [
        "# Data quality report",
        "",
        f"Grid {report['first_day']} to {report['last_day']} at "
        f"{report['resolution_minutes']} minutes ({report['timezone']}).",
        "",
        "| Series | First day | Last day | Coverage | Missing days | "
        "Partial days | DST filled | Min | Max | Out of bounds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in report["series"].items():
        if not entry["observed"]:
            lines.append(f"| {name} | never observed | | | | | | | | |")
            continue
        lines.append(
            f"| {name} | {entry['first_day']} | {entry['last_day']} | "
            f"{entry['coverage_within_span']:.1%} | {entry['missing_days']} | "
            f"{entry['partially_missing_days']} | "
            f"{entry['dst_interpolated_slots']} | "
            f"{entry['min']:.2f} | {entry['max']:.2f} | "
            f"{entry.get('outside_price_bounds', '')} |"
        )
    files = source_report.get("files", [])
    if files:
        lines += ["", "## Source files", ""]
        for item in files:
            lines.append(
                f"- `{item['path']}`: {item['rows_read']} rows, "
                f"{item['rows_with_invalid_timestamp']} dropped without a "
                f"valid timestamp {item['invalid_timestamp_examples']}, "
                f"non-numeric values {item['non_numeric_values']}."
            )
    return "\n".join(lines) + "\n"
