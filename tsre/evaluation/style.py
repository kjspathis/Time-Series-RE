"""Chart colours and helpers shared by all figures.

The values are the validated reference palette of the visualisation
guidelines. Categorical hues are assigned in the fixed order below and
never cycled: line charts use at most four series with direct labels,
and charts that compare every pair at once, such as scatter plots, use
at most three. Magnitude charts use the single blue ramp, signed values
use the blue to red diverging pair with a neutral grey midpoint.
"""

from collections.abc import Sequence
from typing import Any

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
DEEMPHASIS = "#c3c2b7"

CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
MAX_LINE_SERIES = 4
MAX_PAIRWISE_SERIES = 3

SEQUENTIAL = (
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#104281",
)
SEQUENTIAL_STRONG = "#1c5cab"
SEQUENTIAL_SOFT = "#86b6ef"
DIVERGING_LOW = "#2a78d6"
DIVERGING_HIGH = "#e34948"
DIVERGING_MID = "#f0efec"

FONT_SIZE = 9
TITLE_SIZE = 10


def sequential_colormap() -> LinearSegmentedColormap:
    """Continuous blue ramp for magnitude.

    Returns:
        Colormap from the lightest to the darkest blue step.
    """
    return LinearSegmentedColormap.from_list("tsre_sequential", SEQUENTIAL)


def diverging_colormap() -> LinearSegmentedColormap:
    """Blue to red ramp with a neutral midpoint for signed values.

    Returns:
        Colormap for values that can be positive or negative.
    """
    return LinearSegmentedColormap.from_list(
        "tsre_diverging", [DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH]
    )


def new_figure(width: float, height: float) -> Figure:
    """Create a figure on the chart surface.

    Args:
        width: Width in inches.
        height: Height in inches.

    Returns:
        The figure.
    """
    figure = Figure(figsize=(width, height), facecolor=SURFACE)
    return figure


def style_axis(
    axis: Axes,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    grid_axis: str = "y",
) -> None:
    """Apply recessive chrome to an axis.

    Args:
        axis: Axis to style.
        title: Optional title.
        xlabel: Optional label of the horizontal axis.
        ylabel: Optional label of the vertical axis.
        grid_axis: Axis carrying hairline gridlines, or ``"none"``.
    """
    axis.set_facecolor(SURFACE)
    if title:
        axis.set_title(
            title, color=INK_PRIMARY, fontsize=TITLE_SIZE, loc="left"
        )
    if xlabel:
        axis.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=FONT_SIZE)
    if ylabel:
        axis.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=FONT_SIZE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(BASELINE)
        axis.spines[side].set_linewidth(1.0)
    axis.tick_params(colors=INK_MUTED, labelsize=FONT_SIZE, length=3)
    if grid_axis != "none":
        axis.grid(
            axis=grid_axis, color=GRID, linewidth=0.8, alpha=1.0, zorder=0
        )
        axis.set_axisbelow(True)


def legend(axis: Axes, **options: Any) -> None:
    """Add a legend in muted ink.

    Args:
        axis: Axis holding the labelled artists.
        **options: Extra options of the matplotlib legend call.
    """
    settings = {
        "fontsize": FONT_SIZE,
        "frameon": False,
        "labelcolor": INK_SECONDARY,
    }
    settings.update(options)
    axis.legend(**settings)


def place_end_labels(
    axis: Axes, labels: Sequence[tuple[float, str, str, int]]
) -> None:
    """Write direct labels at the end of lines without overlap.

    Labels are pushed apart vertically until they clear each other, so
    a legend box is not needed.

    Args:
        axis: Axis holding the lines.
        labels: Value, text, colour and last slot of every line.
    """
    if not labels:
        return
    low, high = axis.get_ylim()
    gap = (high - low) * 0.055
    ordered = sorted(labels, key=lambda item: item[0])
    positions = [item[0] for item in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + gap)
    for position, (value, text, color, slot) in zip(
        positions, ordered, strict=True
    ):
        axis.annotate(
            text,
            (slot, value),
            xytext=(slot + 1.0, position),
            color=color,
            fontsize=FONT_SIZE,
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )


def save(figure: Figure, path: Any) -> None:
    """Write a figure and release it.

    Args:
        figure: Figure to write.
        path: Destination file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    figure.clear()
