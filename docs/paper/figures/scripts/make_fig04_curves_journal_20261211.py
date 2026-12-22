"""Fig. 4: correction curves for three final-test (V2d) conditions: no correction, physics term only
(tau_meas/R) and the released model, with the Monte Carlo points (1 mm region). AO width 8.3 cm.
Data: ../data/fig_sec23.npz (fig_data_sec23_20261211.py).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_style_journal import (BLACK, BLUE, GRAY, MARKER_EDGE_LW, MARKER_SIZE, RED, DATA_LW, FONT_SIZE_ANNOT,
                                journal_figure, journal_rcparams, save_journal, style_axis_journal)

AO_COL_CM = 8.3
CONDS = ("D23", "D13", "D09")


def main() -> None:
    z = np.load(HERE.parent / "data" / "fig_sec23.npz")
    tau = z["tau"]
    journal_rcparams(plt)
    fig, axes = journal_figure(plt, width_cm=AO_COL_CM, height_cm=16.5, nrows=3, ncols=1)
    for i, (ax, cid) in enumerate(zip(axes, CONDS)):
        mc = z[f"mc_{cid}"]
        ha, n, d = z[f"cond_{cid}"]
        inv_r = float(z[f"invR_{cid}"][0])
        xmax = max(1.05 * mc[:, 1].max(), 1.0)
        x = tau[tau <= xmax]
        ax.plot(x, x, ":", color=GRAY, lw=1.0, label="no correction")
        ax.plot(x, x * inv_r, "--", color=BLUE, lw=1.1, label="$\\tau_{meas}/R$")
        ax.plot(x, z[f"curve_{cid}"][tau <= xmax], "-", color=BLACK, lw=DATA_LW, label="proposed")
        ax.plot(mc[:, 1], mc[:, 0], "o", color=RED, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW,
                label="Monte Carlo")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 8.4)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.text(0.03, 0.95, f"({'abc'[i]})", transform=ax.transAxes, va="top", fontsize=12)
        style_axis_journal(ax, xlabel="$\\tau_{meas}$" if i == 2 else None, ylabel="$\\tau_{true}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=FONT_SIZE_ANNOT, handlelength=1.6, columnspacing=0.8, handletextpad=0.3)
    out = HERE.parent / "out" / "fig04_curves.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
