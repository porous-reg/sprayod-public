"""Fig. 8: (a) correction factor versus droplet diameter at tau_meas = 1 (Mie ripple of the
single-scattering ratio); (b) recovery of the injected volume for the spray of Ref. [16] (Table 9).

AO column width 8.3 cm. Data: ../data/fig56_model.npz, Table 9 (values read from Figs. 14b and 15b of Ref. [16]).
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
                                journal_figure, journal_rcparams, panel_label, save_journal, style_axis_journal)

AO_COL_CM = 8.3
KIM_D = [7.0, 8.5, 10.0, 12.0, 16.0]
KIM_F1 = [1.57, 1.72, 1.87, 1.89, 1.92]  # Ref. [16] Fig. 10, tau_meas = 1 (Table 8)
P = np.array([50, 100, 150, 200, 350])
D32_RANGE = [(10.15, 16.85), (9.2, 12.25), (8.25, 9.98), (7.48, 8.62), (7.08, 7.42)]
UNCORR = [50.7, 50.8, 51.6, 51.0, 48.6]
KIM_MC = [98.4, 94.3, 93.8, 90.6, 85.2]
PROP_RANGE = [96.3, 94.2, 92.7, 91.0, 84.2]
PROP_DEQ = [99.1, 99.4, 101.0, 90.3, 82.0]


def main() -> None:
    data = np.load(HERE.parent / "data" / "fig56_model.npz")
    journal_rcparams(plt)
    fig, (ax1, ax2) = journal_figure(plt, width_cm=AO_COL_CM, height_cm=16.5, nrows=2, ncols=1)

    # (a) factor versus d
    d = data["d_grid"]
    ax1.plot(d, data["inv_r"], "--", color=GRAY, lw=1.0)
    ax1.plot(d, data["factor_tau1"], "-", color=BLACK, lw=DATA_LW)
    ax1.plot(KIM_D, KIM_F1, "D", color=RED, ms=MARKER_SIZE, mec=RED, mew=MARKER_EDGE_LW)
    for i, ((lo, hi), p) in enumerate(reversed(list(zip(D32_RANGE, P)))):
        y = 0.84 + 0.10 * i
        ax1.plot([lo, hi], [y, y], "-", color=BLUE, lw=2.2, solid_capstyle="butt")
        ax1.text(lo - 0.15, y, f"{p}", color=BLUE, fontsize=FONT_SIZE_ANNOT, ha="right", va="center")
    ax1.set_xlim(4, 17)
    ax1.set_ylim(0.76, 2.1)
    ax1.text(16.85, 1.29, "$D_{32}(z)$ range (bar), Ref. [16]", color=BLUE, fontsize=FONT_SIZE_ANNOT, ha="right", va="bottom")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLACK, lw=DATA_LW, label="proposed"),
               Line2D([], [], color=GRAY, ls="--", lw=1.0, label="$1/R$"),
               Line2D([], [], color=RED, marker="D", ls="none", ms=MARKER_SIZE, label="Monte Carlo, Ref. [16]")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, handlelength=1.4, columnspacing=0.8,
               handletextpad=0.3, fontsize=FONT_SIZE_ANNOT)
    style_axis_journal(ax1, xlabel="Droplet diameter, $d$ (µm)", ylabel="$\\tau_{true}/\\tau_{meas}$ at $\\tau_{meas}$ = 1")
    ax1.text(0.02, 0.97, "(a)", transform=ax1.transAxes, ha="left", va="top", fontsize=12)

    # (b) recovery versus injection pressure
    ax2.axhline(100, color=GRAY, ls="--", lw=0.8)
    ax2.plot(P, UNCORR, "o-", color=GRAY, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW, lw=1.0)
    ax2.plot(P, KIM_MC, "D-", color=BLACK, ms=MARKER_SIZE, mew=MARKER_EDGE_LW, lw=DATA_LW)
    ax2.plot(P, PROP_RANGE, "s-", color=RED, mfc="white", ms=MARKER_SIZE + 0.5, mew=MARKER_EDGE_LW, lw=DATA_LW)
    ax2.plot(P, PROP_DEQ, "^:", color=BLUE, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW, lw=1.0)
    ax2.set_xlim(30, 370)
    ax2.set_ylim(40, 110)
    ax2.set_xticks(P)
    ax2.text(360, 55.5, "uncorrected", color=GRAY, fontsize=FONT_SIZE_ANNOT, ha="right")
    ax2.text(205, 78.5, "Monte Carlo, Ref. [16]", color=BLACK, fontsize=FONT_SIZE_ANNOT, ha="center")
    ax2.text(205, 73.0, "proposed, $D_{32}(z)$ range", color=RED, fontsize=FONT_SIZE_ANNOT, ha="center")
    ax2.text(205, 67.5, "proposed, one $D^*_{eq}$", color=BLUE, fontsize=FONT_SIZE_ANNOT, ha="center")
    style_axis_journal(ax2, xlabel="Injection pressure (bar)", ylabel="$V_{PLV}/V_{inj}$ (%)")
    panel_label(ax2, "(b)", loc="inside")

    out = HERE.parent / "out" / "fig08_kim_volume.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
