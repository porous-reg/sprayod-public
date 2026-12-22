"""Fig. 2: conditions of the training data and of the two final test sets, in three projections of
(omega_d, N, d). Training: 840 grid conditions + 120 off-grid conditions; V2d and V2e: 24 each.
AO width 8.3 cm. Data: ../data/fig_sec23.npz.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_style_journal import (BLACK, BLUE, GRAY, MARKER_EDGE_LW, MARKER_SIZE, RED, FONT_SIZE_ANNOT,
                                journal_figure, journal_rcparams, save_journal, style_axis_journal)

AO_COL_CM = 8.3
LAB = {0: "$\\omega_d$ (°)", 1: "$N$", 2: "$d$ (µm)"}
PAIRS = ((0, 1), (0, 2), (1, 2))
LIM = {0: (-1.5, 31.5), 1: (0.6, 8.4), 2: (1.5, 22.5)}


def main() -> None:
    z = np.load(HERE.parent / "data" / "fig_sec23.npz")
    tr, grid = z["train_cond"], z["train_grid"].astype(bool)
    v2d, v2e = z["v2d_cond"], z["v2e_cond"]
    journal_rcparams(plt)
    fig, axes = journal_figure(plt, width_cm=AO_COL_CM, height_cm=17.0, nrows=3, ncols=1)
    for i, (ax, (a, b)) in enumerate(zip(axes, PAIRS)):
        ax.plot(tr[grid, a], tr[grid, b], "s", color=GRAY, ms=3.0, mew=0, alpha=0.5,
                label=f"grid ({grid.sum()})")
        ax.plot(tr[~grid, a], tr[~grid, b], "+", color=BLUE, ms=3.5, mew=0.7,
                label=f"off-grid ({(~grid).sum()})")
        ax.plot(v2d[:, a], v2d[:, b], "o", color=BLACK, ms=MARKER_SIZE, label="V2d (24)")
        ax.plot(v2e[:, a], v2e[:, b], "^", color=RED, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW,
                label="V2e (24)")
        ax.set_xlim(LIM[a])
        ax.set_ylim(LIM[b])
        ax.text(0.02, 0.97, f"({'abc'[i]})", transform=ax.transAxes, va="top", fontsize=12,
                bbox=dict(fc="white", ec="none", pad=0.5))
        style_axis_journal(ax, xlabel=LAB[a], ylabel=LAB[b])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
               fontsize=FONT_SIZE_ANNOT, handlelength=1.2, columnspacing=0.8, handletextpad=0.3)
    out = HERE.parent / "out" / "fig02_domain.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
