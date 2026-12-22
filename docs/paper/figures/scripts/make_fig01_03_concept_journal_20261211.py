"""Figs. 1 and 3: concept figures (Section 2). AO width 8.3 cm. Not to scale.

Fig. 1: simulated DBI setup (Table 1): diffuse source with half-angle omega_d, 5 mm droplet slab,
reference lens (f = 135 mm, D = f/N) at z = 1230 mm, collection half-angle omega_c, camera.
Fig. 3: (a) photon paths that reach the camera; (b) Eq. (4) for one V2d condition (D13):
tau_meas, physics term tau_meas/R and the released model; the gap between the last two is r.
Data for (b): ../data/fig_sec23.npz.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_style_journal import (BLACK, BLUE, GRAY, RED, DATA_LW, FONT_SIZE_ANNOT, MARKER_SIZE, MARKER_EDGE_LW,
                                journal_figure, journal_rcparams, save_journal, style_axis_journal)

AO_COL_CM = 8.3
FS = FONT_SIZE_ANNOT
LIGHT = "#DCE9F5"


def arrow(ax, p0, p1, color=BLACK, lw=1.0, style="-|>", ms=7, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


def slab(ax, x0, w, h, seed=1, n=60):
    ax.add_patch(Rectangle((x0, -h / 2), w, h, fc=LIGHT, ec=BLACK, lw=0.8))
    rng = np.random.default_rng(seed)
    ax.plot(x0 + w * rng.uniform(0.1, 0.9, n), h * rng.uniform(-0.46, 0.46, n), "o", color=BLUE, ms=1.2, mew=0)


def fig1() -> None:
    fig, ax = journal_figure(plt, width_cm=AO_COL_CM, height_cm=4.6)
    ax.set_xlim(-4, 100)
    ax.set_ylim(-24, 19)
    ax.set_aspect("equal")
    ax.axis("off")
    # diffuse source and its half-angle
    ax.add_patch(Rectangle((4, -11), 2.2, 22, fc=GRAY, ec=BLACK, lw=0.8))
    for a in (-14, 0, 14):
        t = np.radians(a)
        arrow(ax, (6.2, 0), (6.2 + 15 * np.cos(t), 15 * np.sin(t)), color=GRAY, lw=0.8, ms=5)
    ax.add_patch(Arc((6.2, 0), 18, 18, theta1=0, theta2=14, color=BLACK, lw=0.7))
    ax.text(16.0, 1.4, "$\\omega_d$", fontsize=FS)
    ax.text(6.0, -13, "diffuse\nsource", ha="center", va="top", fontsize=FS)
    # slab
    slab(ax, 29, 5, 22)
    ax.text(31.5, -13, "slab\n5 mm", ha="center", va="top", fontsize=FS)
    # lens and collection cone
    lx, lr = 76, 9.0
    ax.add_patch(Ellipse((lx, 0), 3.0, 2 * lr, fc="white", ec=BLACK, lw=1.0))
    for s_ in (1, -1):
        ax.plot([31.5, lx], [0, s_ * lr], color=RED, lw=0.8)
    ax.add_patch(Arc((31.5, 0), 30, 30, theta1=0, theta2=np.degrees(np.arctan(lr / (lx - 31.5))),
                     color=RED, lw=0.8))
    ax.text(47.5, 1.4, "$\\omega_c$", color=RED, fontsize=FS)
    ax.text(lx, lr + 1.2, "lens, $D = f/N$", ha="center", va="bottom", fontsize=FS)
    # camera
    ax.add_patch(Rectangle((91, -5), 3.0, 10, fc=BLACK, ec=BLACK))
    ax.plot([lx, 91], [lr, 0], color=GRAY, lw=0.6)
    ax.plot([lx, 91], [-lr, 0], color=GRAY, lw=0.6)
    ax.text(92.5, -7, "camera", ha="center", va="top", fontsize=FS)
    # distance
    arrow(ax, (42, -20), (lx, -20), style="<|-|>", lw=0.7, ms=5)
    ax.text((42 + lx) / 2, -19.2, "$z$ = 1230 mm", ha="center", va="bottom", fontsize=FS)
    out = HERE.parent / "out" / "fig01_setup.png"
    save_journal(fig, str(out))
    print("wrote", out)


def fig2() -> None:
    fig, (ax, bx) = journal_figure(plt, width_cm=AO_COL_CM, height_cm=13.5, nrows=2, ncols=1,
                                   height_ratios=[1.0, 1.35])
    # (a) photon paths
    ax.set_xlim(0, 100)
    ax.set_ylim(-31, 27)
    ax.set_aspect("equal")
    ax.axis("off")
    slab(ax, 30, 14, 32, seed=3, n=80)
    ax.add_patch(Ellipse((88, 0), 2.6, 18, fc="white", ec=BLACK, lw=1.0))
    paths = (([(2, 0), (88, 0)], BLACK, "1"),
             ([(2, 6.5), (36, 6.5), (88, 5.0)], BLUE, "2"),
             ([(2, -8), (33, -8), (38, -3), (35, 1), (41, -4), (88, -6)], RED, "3"),
             ([(2, 13), (39, 13), (58, 20)], GRAY, "4"))
    for pts, c, lab in paths:
        xs, ys = zip(*pts)
        ax.plot(xs[:-1], ys[:-1], color=c, lw=1.0)
        arrow(ax, pts[-2], pts[-1], color=c, lw=1.0, ms=6)
        for p_ in pts[1:-1]:
            ax.plot(*p_, "o", color=c, ms=2.5)
        ax.text(4, pts[0][1] + 0.6, lab, color=c, fontsize=FS, va="bottom")
    ax.text(37, -17, "slab", fontsize=FS, ha="center", va="top")
    ax.text(88, 10, "lens", fontsize=FS, ha="center", va="bottom")
    ax.text(100, -17, "1: true transmission", fontsize=FS, ha="right", va="top")
    ax.text(100, -24, "2, 3: counted as transmitted", fontsize=FS, ha="right", va="top")
    ax.text(0, 27, "(a)", fontsize=12, va="top")

    # (b) Eq. (4) for D13
    z = np.load(HERE.parent / "data" / "fig_sec23.npz")
    tau = z["tau"]
    inv_r = float(z["invR_D13"][0])
    mc = z["mc_D13"]
    m = tau <= 2.3
    x, yc = tau[m], z["curve_D13"][m]
    bx.plot(x, x, ":", color=GRAY, lw=1.0)
    bx.plot(x, x * inv_r, "--", color=BLUE, lw=1.1)
    bx.plot(x, yc, "-", color=BLACK, lw=DATA_LW)
    bx.fill_between(x, x * inv_r, yc, where=yc > x * inv_r, color=RED, alpha=0.18, lw=0)
    bx.plot(mc[:, 1], mc[:, 0], "o", color=RED, mfc="white", ms=MARKER_SIZE - 0.5, mew=MARKER_EDGE_LW)
    bx.text(2.25, 2.55, "$\\tau_{meas}$", color=GRAY, fontsize=FS, ha="right", va="bottom")
    bx.text(2.25, 4.7, "$\\tau_{meas}/R$", color=BLUE, fontsize=FS, ha="right", va="top")
    bx.text(0.08, 5.6, "proposed, Eq. (4)", fontsize=FS, ha="left")
    bx.text(1.90, 5.45, "$r$", color=RED, fontsize=FS)
    bx.text(0.03, 0.95, "(b)", transform=bx.transAxes, fontsize=12, va="top")
    bx.set_xlim(0, 2.3)
    bx.set_ylim(0, 8.4)
    style_axis_journal(bx, xlabel="$\\tau_{meas}$", ylabel="$\\tau_{true}$")
    out = HERE.parent / "out" / "fig03_paths.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    journal_rcparams(plt)
    fig1()
    fig2()
