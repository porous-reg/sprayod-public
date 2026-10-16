"""
Reusable plotting style for conference/presentation figures.

The defaults intentionally follow the user's MATLAB-style plotting convention:
18 cm x 14 cm figure, 300 dpi export, bold axis labels, thick axes, thick
markers/lines, grid on, and Arial as the MATLAB-like Windows font.

Example:
    import matplotlib.pyplot as plt
    from plot_style import (
        MARKER_SIZE,
        PLOT_DPI,
        PLOT_LINEWIDTH,
        add_legend,
        apply_plot_rcparams,
        style_axis,
        styled_figure,
    )

    apply_plot_rcparams(plt)
    fig, ax = styled_figure(plt)
    ax.plot(x, y, "o", markersize=MARKER_SIZE, linewidth=PLOT_LINEWIDTH)
    style_axis(ax, "Load, %", "Air flow rate, kg/s")
    add_legend(ax)
    fig.savefig("figure.png", dpi=PLOT_DPI)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


CM_TO_IN = 1.0 / 2.54
FIGSIZE_CM = (18.0, 14.0)
CONFERENCE_FIGSIZE_IN = (FIGSIZE_CM[0] * CM_TO_IN, FIGSIZE_CM[1] * CM_TO_IN)

PLOT_DPI = 300
AXIS_LINEWIDTH = 3.0
PLOT_LINEWIDTH = 3.0
MARKER_SIZE = 20.0

FONT_FAMILY = "Arial"
FONT_SIZE = 20

LEGEND_FONT_SIZE = 16
LEGEND_LINEWIDTH = 1.5
LEGEND_MARKER_SCALE = 0.70
LEGEND_FRAME = True

LINE_STYLES = {
    "none": "None",
    "solid": "-",
    "dashed": "--",
}


def apply_plot_rcparams(
    plt: Any,
    font_family: str = FONT_FAMILY,
    font_size: float = FONT_SIZE,
    legend_font_size: float = LEGEND_FONT_SIZE,
) -> None:
    """Apply the reusable rcParams to matplotlib.pyplot."""
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.fontsize": legend_font_size,
        }
    )


def styled_figure(plt: Any) -> tuple[Any, Any]:
    """Create a figure/axis pair with the standard 18 cm x 14 cm size."""
    return plt.subplots(figsize=CONFERENCE_FIGSIZE_IN, constrained_layout=True)


def style_axis(
    ax: Any,
    xlabel: str,
    ylabel: str,
    font_size: float = FONT_SIZE,
    axis_linewidth: float = AXIS_LINEWIDTH,
    grid: bool = True,
) -> None:
    """Apply common axis, label, grid, and box styling."""
    ax.set_xlabel(xlabel, fontweight="bold", fontsize=font_size)
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=font_size)
    ax.tick_params(axis="both", which="both", labelsize=font_size, width=axis_linewidth)
    ax.set_axisbelow(True)
    ax.grid(grid)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(axis_linewidth)


def add_legend(
    ax: Any,
    font_size: float = LEGEND_FONT_SIZE,
    frame_on: bool = LEGEND_FRAME,
    frame_linewidth: float = LEGEND_LINEWIDTH,
    marker_scale: float = LEGEND_MARKER_SCALE,
    location: str = "upper left",
    legend_line_style: str | None = None,
) -> Any:
    """Add a compact legend with optional frame styling."""
    legend = ax.legend(
        loc=location,
        fontsize=font_size,
        frameon=frame_on,
        fancybox=False,
        markerscale=marker_scale,
        handlelength=1.4,
        handletextpad=0.5,
        borderpad=0.35,
        labelspacing=0.3,
    )
    if legend is not None and frame_on:
        frame = legend.get_frame()
        frame.set_linewidth(frame_linewidth)
        frame.set_edgecolor("black")
    if legend is not None and legend_line_style is not None:
        handles = getattr(legend, "legend_handles", None)
        if handles is None:
            handles = getattr(legend, "legendHandles", [])
        for handle in handles:
            if hasattr(handle, "set_linestyle"):
                handle.set_linestyle(legend_line_style)
    return legend


def resolve_line_style(plot_line_style: str) -> str:
    """Convert CLI-friendly style names into matplotlib line styles."""
    try:
        return LINE_STYLES[plot_line_style]
    except KeyError as exc:
        valid = ", ".join(LINE_STYLES)
        raise ValueError(f"Unknown plot_line_style={plot_line_style!r}; choose one of: {valid}") from exc


def derived_plot_path(path: Path, suffix: str) -> Path:
    """Return path with a suffix inserted before the extension."""
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")
