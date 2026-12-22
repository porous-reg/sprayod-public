"""Journal-figure style for the KAOSTS manuscript, modeled on the reference
papers cited in the manuscript (primary model: Kusano & Yamaguchi, JFS 2025).

Measured conventions adopted from the references:
- serif (Times) text matching the printed body, mathtext in STIX;
- tick labels ~8 pt and axis labels ~9 pt at true print size;
- thin four-sided box (0.6 pt), inward ticks, data lines ~1.0 pt;
- open markers ~3.5 pt with white faces; sparse markevery on dense series;
- black as the primary data color with muted accents
  (blue = baseline/forward, red = selected/active, per the project palette);
- subtle light-gray grid only where the reference style uses one
  (iteration-history plots), otherwise no grid;
- series labels as in-plot text rather than boxed legends when few series.

Print geometry (2026-09-01 revision): every manuscript figure is drawn at
the KAOSTS column placement width (7.6 cm; the builder inserts pictures at
7.55 cm, a negligible 0.7% shrink) so the drawn font size IS the printed
font size. Author requirement: in-figure text must be LARGER than the
10.0 pt body text once placed — hence 10.5 pt ticks/annotations and
11.5 pt labels/panel tags. Multi-panel content stacks vertically instead
of shrinking panels. The reference design language (serif/Times, thin
four-sided box, inward ticks, open markers, black + muted blue/red,
in-plot labels) is retained from Kusano & Yamaguchi JFS 2025.

This module intentionally differs from scripts/plot_style.py (the 18x14 cm
presentation convention): manuscript figures follow the journal model at the
user's request; presentation/report figures keep using plot_style.py.
"""

from __future__ import annotations

from typing import Any

CM_TO_IN = 1.0 / 2.54
SINGLE_COL_CM = 7.6
DOUBLE_COL_CM = 7.6  # manuscript figures are always placed at column width
JOURNAL_DPI = 600

# sprayod AO paper (user decision 2026-12-11): all in-figure text 12 pt
FONT_SIZE_TICK = 12.0
FONT_SIZE_LABEL = 12.0
FONT_SIZE_ANNOT = 12.0
FONT_SIZE_PANEL = 12.0

SPINE_LW = 0.8
DATA_LW = 1.3
MARKER_SIZE = 4.5
MARKER_EDGE_LW = 0.9

BLACK = "#000000"
BLUE = "#2E75B6"
RED = "#C0392B"
GRAY = "#8C8C8C"
GRID_COLOR = "#D9D9D9"


def journal_rcparams(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE_TICK,
            "axes.labelsize": FONT_SIZE_LABEL,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "axes.linewidth": SPINE_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": SPINE_LW,
            "ytick.major.width": SPINE_LW,
            "xtick.major.size": 3.6,
            "ytick.major.size": 3.6,
            "lines.linewidth": DATA_LW,
            "lines.markersize": MARKER_SIZE,
            "legend.fontsize": FONT_SIZE_ANNOT,
            "legend.frameon": False,
            "axes.unicode_minus": False,
        }
    )


def journal_figure(plt: Any, width_cm: float = SINGLE_COL_CM, height_cm: float = 6.0, nrows: int = 1, ncols: int = 1, **kwargs):
    return plt.subplots(
        nrows,
        ncols,
        figsize=(width_cm * CM_TO_IN, height_cm * CM_TO_IN),
        constrained_layout=True,
        **kwargs,
    )


def style_axis_journal(ax: Any, xlabel: str | None = None, ylabel: str | None = None, grid: bool = False) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_SIZE_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_SIZE_LABEL)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(SPINE_LW)
    ax.tick_params(axis="both", which="both", labelsize=FONT_SIZE_TICK, width=SPINE_LW, direction="in")
    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID_COLOR, linewidth=0.4)
    else:
        ax.grid(False)


def panel_label(ax: Any, text: str, loc: str = "below") -> None:
    """Kusano-style panel tag, e.g. (a), centered below the axes."""
    if loc == "below":
        ax.text(0.5, -0.32, text, transform=ax.transAxes, ha="center", va="top", fontsize=FONT_SIZE_PANEL)
    else:
        ax.text(0.02, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_SIZE_PANEL)


def inline_label(ax: Any, x: float, y: float, text: str, color: str = BLACK, ha: str = "left", va: str = "center") -> None:
    ax.text(x, y, text, color=color, fontsize=FONT_SIZE_ANNOT, ha=ha, va=va)


def save_journal(fig: Any, path: str) -> None:
    fig.savefig(path, dpi=JOURNAL_DPI, facecolor="white")
