"""Fig. 9: effect of the line-of-sight distribution of the droplets (Section 4.5, limit 3).

Mean absolute change of the corrected tau_true relative to the 5 mm slab, for three conditions
(panels) and seven distributions (x), tau_true = 0.5-4 (filled) and 4.5-8 (open). Lines: MAE of the
model (0.10) and three times the Monte Carlo noise of each range. 1 mm region.
Data: training/results/experiments/c_lineofsight.json. AO width 8.3 cm.
"""
import json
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
ROOT = HERE.parents[3]
PROFILES = ("R5", "T1", "T2", "T3", "S1", "S2", "G1")
XLAB = ("rep.\n5", "2.5", "10", "20", "gap\n10", "gap\n20", "Gauss")
CONDS = (("P", "$\\omega_d$ = 4.6°, $N$ = 4.8, $d$ = 11.35 µm"),
         ("M", "$\\omega_d$ = 15°, $N$ = 3.0, $d$ = 6.29 µm"),
         ("H", "$\\omega_d$ = 25°, $N$ = 6.0, $d$ = 3.4 µm"))
MODEL_MAE = 0.10


def main() -> None:
    res = json.loads((ROOT / "training/results/experiments/c_lineofsight.json").read_text(encoding="utf-8"))
    res = res["results"]["primary_1mm"]
    journal_rcparams(plt)
    fig, axes = journal_figure(plt, width_cm=AO_COL_CM, height_cm=17.0, nrows=3, ncols=1, sharex=True)
    x = np.arange(len(PROFILES))
    for i, (ax, (c, lab)) in enumerate(zip(axes, CONDS)):
        for rng, col, fill, dx, name in (("Range1", BLACK, True, -0.12, "$\\tau_{true}$ = 0.5–4"),
                                         ("Range2", RED, False, 0.12, "$\\tau_{true}$ = 4.5–8")):
            r = res[f"{c}_{rng}"]
            y = [r[p]["d_true_mean_abs"] for p in PROFILES]
            ax.plot(x + dx, y, "o", color=col, mfc=col if fill else "white", ms=MARKER_SIZE,
                    mew=MARKER_EDGE_LW, ls="none", label=name)
            ax.hlines(3 * r["noise_true_mean"], -0.5, len(PROFILES) - 0.5, color=col, ls=":", lw=1.0)
        ax.axhline(MODEL_MAE, color=BLUE, ls="--", lw=1.0)
        ax.axvspan(-0.5, 0.5, color=GRAY, alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(3e-3, 3)
        ax.set_xlim(-0.5, len(PROFILES) - 0.5)
        ax.text(0.98, 0.95, lab, transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_ANNOT)
        ax.text(0.02, 0.95, f"({'abc'[i]})", transform=ax.transAxes, va="top", fontsize=12)
        ax.minorticks_off()
        style_axis_journal(ax, ylabel="Mean |$\\Delta\\tau_{true}$|")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(XLAB, fontsize=FONT_SIZE_ANNOT)
    axes[-1].set_xlabel("Distribution along the line of sight (mm)")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=BLUE, ls="--", lw=1.0), plt.Line2D([], [], color=GRAY, ls=":", lw=1.0)]
    l += ["MAE of the model", "3 × MC noise"]
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=FONT_SIZE_ANNOT, handlelength=1.6,
               columnspacing=0.8, handletextpad=0.3)
    out = HERE.parent / "out" / "fig09_lineofsight.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
