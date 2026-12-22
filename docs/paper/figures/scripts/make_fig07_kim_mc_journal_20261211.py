"""Fig. 7: correction ratio of the model versus the published Monte Carlo table of Ref. [16].

(a) parity of tau_true/tau_meas (Table 8, tau_meas = 1-4); (b) ratio versus tau_meas at d = 16 um.
AO column width 8.3 cm (placement width = drawn width). Data: Table 8 + ../data/fig56_model.npz.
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
TAU = [1, 2, 3, 4]
# Table 8: Ref. [16] (read from its Fig. 10) / released model / model of Section 3
KIM = {("D", 7.0): [1.57, 1.59, 1.61, 1.68], ("D", 8.5): [1.72, 1.74, 1.77, 1.83], ("D", 10): [1.87, 1.89, 1.92, 1.97],
       ("D", 12): [1.89, 1.90, 1.93, 1.98], ("D", 16): [1.92, 1.94, 1.98, 2.04],
       ("C", 8.5): [1.05, 1.06, 1.06, 1.07], ("C", 12): [1.10, 1.11, 1.12, 1.13], ("C", 16): [1.15, 1.17, 1.19, 1.20]}
NEW = {("D", 7.0): [1.55, 1.56, 1.60, 1.68], ("D", 8.5): [1.71, 1.73, 1.77, 1.85], ("D", 10): [1.87, 1.89, 1.93, 2.00],
       ("D", 12): [1.90, 1.92, 1.97, 2.00], ("D", 16): [1.92, 1.94, 1.98, 2.00],
       ("C", 8.5): [1.06, 1.06, 1.07, 1.07], ("C", 12): [1.10, 1.11, 1.13, 1.14], ("C", 16): [1.16, 1.18, 1.19, 1.22]}
OLD = {("C", 8.5): [1.05, 1.05, 1.06, 1.07], ("C", 12): [1.17, 1.15, 1.13, 1.14], ("C", 16): [1.28, 1.23, 1.21, 1.22]}


def clipped(key, i):
    """Values of exactly 2.00 at tau_meas = 4 come from the tau_true = 8 clip and do not test the model."""
    return key[0] == "D" and TAU[i] == 4 and NEW[key][i] >= 2.0


def main() -> None:
    data = np.load(HERE.parent / "data" / "fig56_model.npz")
    journal_rcparams(plt)
    fig, (ax1, ax2) = journal_figure(plt, width_cm=AO_COL_CM, height_cm=15.0, nrows=2, ncols=1)

    # (a) parity
    lim = (1.0, 2.1)
    x = np.array(lim)
    ax1.plot(x, x, "-", color=BLACK, lw=0.8)
    ax1.plot(x, x + 0.03, "--", color=GRAY, lw=0.8)
    ax1.plot(x, x - 0.03, "--", color=GRAY, lw=0.8)
    for key, kim in KIM.items():
        for i in range(4):
            if clipped(key, i):
                continue
            mk = "o" if key[0] == "D" else "^"
            ax1.plot(kim[i], NEW[key][i], mk, color=BLACK, ms=MARKER_SIZE, mec=BLACK, mew=MARKER_EDGE_LW)
            if key in OLD and abs(OLD[key][i] - NEW[key][i]) > 0.02:
                ax1.plot(kim[i], OLD[key][i], "s", color=RED, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_aspect("equal")
    ax1.set_xticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax1.set_yticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax1.text(1.62, 1.86, "diffuse, $\\omega_d$ = 4.6°", fontsize=FONT_SIZE_ANNOT, ha="right")
    ax1.text(1.20, 1.03, "collimated, $\\omega_d$ = 0°", fontsize=FONT_SIZE_ANNOT, ha="left")
    ax1.text(1.20, 1.29, "before fix", color=RED, fontsize=FONT_SIZE_ANNOT, ha="left", va="center")
    ax1.text(1.98, 1.71, "±0.03", color=GRAY, fontsize=FONT_SIZE_ANNOT, ha="center")
    style_axis_journal(ax1, xlabel="Ratio, Monte Carlo of Ref. [16]", ylabel="Ratio, proposed model")
    panel_label(ax1, "(a)", loc="inside")

    # (b) ratio versus tau_meas at d = 16 um
    tau = data["tau"]
    for ha, key, ls in ((4.6, ("D", 16), "-"), (0.0, ("C", 16), "-")):
        r = data[f"ratio_ha{ha}_d16.0"]
        ok = tau * r < 7.999  # drop the points where tau_true reaches the clip at 8
        ax2.plot(tau[ok], r[ok], ls, color=BLACK, lw=DATA_LW)
        mk = "o" if key[0] == "D" else "^"
        ax2.plot(TAU, KIM[key], mk, color=BLUE, mfc="white", ms=MARKER_SIZE + 0.5, mew=MARKER_EDGE_LW)
    ax2.plot(TAU, OLD[("C", 16)], "s", color=RED, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW)
    ax2.set_xlim(0, 4.2)
    ax2.set_ylim(1.0, 2.15)
    ax2.text(0.3, 1.85, "diffuse", fontsize=FONT_SIZE_ANNOT)
    ax2.text(0.3, 1.08, "collimated", fontsize=FONT_SIZE_ANNOT)
    ax2.text(1.35, 1.29, "before fix", color=RED, fontsize=FONT_SIZE_ANNOT, va="center")
    ax2.text(2.2, 1.62, "line: proposed\nopen: Ref. [16]", fontsize=FONT_SIZE_ANNOT, va="center")
    style_axis_journal(ax2, xlabel="Measured optical depth, $\\tau_{meas}$", ylabel="$\\tau_{true}/\\tau_{meas}$")
    panel_label(ax2, "(b)", loc="inside")
    ax2.text(0.98, 0.04, "$d$ = 16 µm", transform=ax2.transAxes, ha="right", fontsize=FONT_SIZE_ANNOT)

    out = HERE.parent / "out" / "fig07_kim_mc.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
