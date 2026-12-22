"""Fig. 5: final test set V2d (24 conditions, 384 points, 1 mm region; Section 3.1-3.2).

(a) predicted tau_true versus Monte Carlo tau_true: no correction, physics term only, proposed
(the model evaluated in Section 3, commit d954f90); (b) RMSE per tau_true bin (v2d_eval.json, primary key).
AO width 8.3 cm. Data: ../data/fig_sec23.npz, training/results/v2d/v2d_eval.json.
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
from plot_style_journal import (BLACK, BLUE, GRAY, MARKER_EDGE_LW, MARKER_SIZE, RED, DATA_LW, FONT_SIZE_ANNOT,
                                journal_figure, journal_rcparams, save_journal, style_axis_journal)

AO_COL_CM = 8.3
ROOT = HERE.parents[3]
BINS = ["0-1", "1-2", "2-4", "4-6", "6-8"]
CENTRES = [0.5, 1.5, 3.0, 5.0, 7.0]


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def main() -> None:
    z = np.load(HERE.parent / "data" / "fig_sec23.npz")
    t = z["true"]
    ev = json.loads((ROOT / "training/results/v2d/v2d_eval.json").read_text(encoding="utf-8"))["primary"]["methods"]
    journal_rcparams(plt)
    fig, (ax1, ax2) = journal_figure(plt, width_cm=AO_COL_CM, height_cm=15.0, nrows=2, ncols=1)
    series = (("no correction", z["meas"], GRAY, "v", "no_correction"),
              ("physics term only", z["pred_e"], BLUE, "s", "e"),
              ("proposed", z["pred_a"], BLACK, "o", "a"))
    ax1.plot([0, 8.3], [0, 8.3], "-", color=BLACK, lw=0.6)
    for lab, p, c, mk, _ in series:
        ax1.plot(t, p, mk, color=c, mfc="white" if c != BLACK else c, ms=2.6, mew=0.6, alpha=0.8,
                 label=None)
    ax1.set_xlim(0, 8.3)
    ax1.set_ylim(0, 8.3)
    style_axis_journal(ax1, xlabel="$\\tau_{true}$, Monte Carlo", ylabel="$\\tau_{true}$, predicted")
    ax1.text(0.03, 0.97, "(a)", transform=ax1.transAxes, va="top", fontsize=12)

    for lab, _, c, mk, k in series:
        r = [ev[k]["by_true_bin"][b]["rmse"] for b in BINS]
        ax2.plot(CENTRES, r, mk + "-", color=c, mfc="white" if c != BLACK else c, ms=MARKER_SIZE,
                 mew=MARKER_EDGE_LW, lw=DATA_LW if c == BLACK else 1.0, label=lab)
    ax2.set_yscale("log")
    ax2.set_xlim(0, 8)
    ax2.set_ylim(0.03, 10)
    ax2.set_xticks([0, 1, 2, 4, 6, 8])
    ax2.minorticks_off()
    fig.legend(*ax2.get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=FONT_SIZE_ANNOT, handlelength=1.6, columnspacing=0.8, handletextpad=0.3)
    style_axis_journal(ax2, xlabel="$\\tau_{true}$, Monte Carlo", ylabel="RMSE of $\\tau_{true}$")
    ax2.text(0.03, 0.97, "(b)", transform=ax2.transAxes, va="top", fontsize=12)
    out = HERE.parent / "out" / "fig05_v2d.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
