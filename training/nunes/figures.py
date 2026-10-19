"""V4 figures (journal style, 7.6 cm column): Nunes et al. (2026) vs Multi-Scattering and sprayod.

Run after ``python -m training.nunes.compare`` (needs training/results/v4/nunes_ratios.csv):
    python -m training.nunes.figures
Writes PNG (600 dpi) and PDF to training/results/v4/ and PNG copies to docs/img/v4/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from training.data import TARGET, load_dataset, split_conditions  # noqa: E402
from training.nunes.compare import (ANOMALOUS_CONDITIONS, DIA, FS, HA, ILLUMINATIONS,  # noqa: E402
                                    LOW_OD, MEAS, OUT_DIR, _sprayod_lut)
from training.nunes.plot_style_journal import (BLACK, BLUE, DATA_LW, FONT_SIZE_ANNOT,  # noqa: E402
                                               GRAY, MARKER_EDGE_LW, MARKER_SIZE, RED,
                                               SINGLE_COL_CM, inline_label, journal_figure,
                                               journal_rcparams, save_journal,
                                               style_axis_journal)

DOC_IMG = Path(__file__).resolve().parents[2] / "docs" / "img" / "v4"
NAMES = {"sprayod": "sprayod LUT", "cone": "Nunes cone", "pyramid": "Nunes pyramid",
         "pyramid_tan": "Nunes pyramid-tan"}
COLORS = {"sprayod": BLACK, "cone": GRAY, "pyramid": BLUE, "pyramid_tan": RED}
MARKERS = {"sprayod": "o", "cone": "s", "pyramid": "^", "pyramid_tan": "D"}


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    ratios = pd.read_csv(OUT_DIR / "nunes_ratios.csv")
    cols = [HA, FS, DIA] + [f"ratio_{i}" for i in ILLUMINATIONS]
    data = load_dataset()
    df = data.merge(ratios[cols], on=[HA, FS, DIA], how="left", validate="many_to_one")
    _, test = split_conditions(data)
    test = test.merge(ratios[cols], on=[HA, FS, DIA], how="left", validate="many_to_one")
    test["pred_sprayod"] = _sprayod_lut(test)
    for ill in ILLUMINATIONS:
        for f in (df, test):
            f[f"pred_{ill}"] = f[MEAS] / f[f"ratio_{ill}"]
    return df, test


def _is_anomalous(f: pd.DataFrame) -> np.ndarray:
    key = f[[HA, FS, DIA]].to_numpy(float)
    return np.any([np.all(np.isclose(key, c), axis=1) for c in ANOMALOUS_CONDITIONS], axis=0)


def _save(fig, name: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_IMG.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    save_journal(fig, str(png))
    fig.savefig(OUT_DIR / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    shutil.copy2(png, DOC_IMG / png.name)
    return [png, DOC_IMG / png.name]


def fig_low_od(df: pd.DataFrame) -> list[Path]:
    """(a) Nunes ratio vs simulated tau_meas/tau_true at tau_true 0.5 and 1.0, one panel per variant."""
    sub = df[np.isin(df[TARGET].round(6), LOW_OD)].copy()
    sub["sim"] = sub[MEAS] / sub[TARGET]
    bad = _is_anomalous(sub)
    fig, axes = journal_figure(plt, SINGLE_COL_CM, 17.5, nrows=3, ncols=1, sharex=True)
    cmap = plt.get_cmap("viridis")
    for k, (ax, ill) in enumerate(zip(axes, ILLUMINATIONS)):
        ok = sub[~bad]
        sc = ax.scatter(ok["sim"], ok[f"ratio_{ill}"], c=ok[HA], cmap=cmap, vmin=0, vmax=30,
                        s=7, linewidths=0, alpha=0.8)
        ax.scatter(sub[bad]["sim"], sub[bad][f"ratio_{ill}"], s=22, facecolors="none",
                   edgecolors=RED, linewidths=MARKER_EDGE_LW)
        ax.plot([0, 1.05], [0, 1.05], "--", color=GRAY, lw=0.9)
        med = np.median(np.abs(ok[f"ratio_{ill}"] - ok["sim"]))
        ax.set_xlim(0.1, 1.03)
        ax.set_ylim(0.1, 1.03)
        inline_label(ax, 0.14, 0.97, f"({'abc'[k]}) {NAMES[ill]}", va="top")
        inline_label(ax, 1.0, 0.14, "median |diff|\n" + f"{med:.3f}", ha="right", va="bottom")
        style_axis_journal(ax, ylabel=r"Nunes $1-h/g$")
        if bad.any():
            ax.text(0.53, 0.87, "ID 470", color=RED, fontsize=FONT_SIZE_ANNOT, va="center")
    style_axis_journal(axes[-1], xlabel=r"simulated $\tau_\mathrm{meas}/\tau_\mathrm{true}$",
                       ylabel=r"Nunes $1-h/g$")
    cb = fig.colorbar(sc, ax=axes, orientation="horizontal", location="bottom",
                      fraction=0.035, pad=0.02, aspect=30)
    cb.set_label("diffuser half-angle (deg)")
    cb.set_ticks([0, 10, 20, 30])
    return _save(fig, "v4_fig_a_low_od_consistency")


def fig_error_vs_tau(test: pd.DataFrame) -> list[Path]:
    """(b) prediction error vs tau_true (median and IQR) on the V1 holdout."""
    levels = np.sort(test[TARGET].unique())
    fig, axes = journal_figure(plt, SINGLE_COL_CM, 13.0, nrows=2, ncols=1)
    for k, (ax, lim) in enumerate(zip(axes, (8.0, 2.0))):
        for name in ["cone", "pyramid", "pyramid_tan", "sprayod"]:
            err = test[f"pred_{name}"] - test[TARGET]
            q = np.array([np.percentile(err[test[TARGET] == t], [25, 50, 75]) for t in levels])
            sel = levels <= lim + 1e-9
            ax.fill_between(levels[sel], q[sel, 0], q[sel, 2], color=COLORS[name], alpha=0.18, lw=0)
            ax.plot(levels[sel], q[sel, 1], "-", color=COLORS[name], lw=DATA_LW,
                    marker=MARKERS[name], ms=MARKER_SIZE - 1,
                    mfc=COLORS[name] if name == "sprayod" else "white", mew=MARKER_EDGE_LW,
                    label=NAMES[name])
        ax.axhline(0, color=GRAY, lw=0.6)
        if lim > 2:
            ax.axvspan(2.0, 8.2, color="#EFEFEF", zorder=0, lw=0)
            inline_label(ax, 2.2, 0.9, "multiple scattering" + "\n" + "dominates", va="top")
            ax.set_xlim(-0.2, 8.2)
            ax.set_ylim(top=1.0)
            ax.legend(loc="lower left", handlelength=1.5, labelspacing=0.15, borderaxespad=0.3)
        else:
            ax.set_xlim(-0.05, 2.05)
        style_axis_journal(ax, xlabel=r"$\tau_\mathrm{true}$",
                           ylabel=r"error $\hat\tau_\mathrm{true}-\tau_\mathrm{true}$")
        ax.text(0.97 if k == 0 else 0.03, 0.04, f"({'ab'[k]})", transform=ax.transAxes,
                ha="right" if k == 0 else "left", va="bottom")
    return _save(fig, "v4_fig_b_error_vs_tau")


def fig_rmse_by_angle() -> list[Path]:
    """(c) RMSE by diffuser half-angle on the V1 holdout (read from v4_results.json)."""
    ho = json.loads((OUT_DIR / "v4_results.json").read_text(encoding="utf-8"))["holdout"]
    blocks = {"sprayod": ho["sprayod_lut"], **ho["nunes"]}
    names = ["sprayod", "cone", "pyramid", "pyramid_tan"]
    angles = list(blocks["sprayod"]["by_half_angle"])
    fig, axes = journal_figure(plt, SINGLE_COL_CM, 15.0, nrows=2, ncols=1, sharex=True)
    panels = (("by_half_angle_true_od_le2", r"$\tau_\mathrm{true}\leq 2$"),
              ("by_half_angle", r"all $\tau_\mathrm{true}$"))
    for k, (ax, (key, title)) in enumerate(zip(axes, panels)):
        for j, name in enumerate(names):
            r = [blocks[name][key][a]["rmse"] for a in angles]
            y = np.arange(len(angles)) + (j - 1.5) * 0.17
            ax.plot(r, y, MARKERS[name], color=COLORS[name], ms=MARKER_SIZE + 0.5,
                    mfc=COLORS[name] if name == "sprayod" else "white", mew=MARKER_EDGE_LW,
                    ls="none", label=NAMES[name])
        ax.set_xscale("log")
        ax.set_xlim(0.005, 3.0)
        ax.set_yticks(np.arange(len(angles)), [f"{float(a):g}" for a in angles])
        ax.set_ylim(len(angles) - 0.5, -0.5)
        for yy in np.arange(len(angles) - 1) + 0.5:
            ax.axhline(yy, color="#E5E5E5", lw=0.4, zorder=0)
        style_axis_journal(ax, ylabel="diffuser half-angle (deg)")
        ax.text(0.97, 0.97, f"({'ab'[k]}) " + title, transform=ax.transAxes, ha="right", va="top")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0,
                   labelspacing=0.15, columnspacing=0.8)
    style_axis_journal(axes[-1], xlabel="RMSE", ylabel="diffuser half-angle (deg)")
    return _save(fig, "v4_fig_c_rmse_by_angle")


def main() -> None:
    journal_rcparams(plt)
    df, test = _frames()
    for p in fig_low_od(df) + fig_error_vs_tau(test) + fig_rmse_by_angle():
        print(p)


if __name__ == "__main__":
    main()
