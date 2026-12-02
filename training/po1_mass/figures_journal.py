"""Section 4 figures (journal style, 7.6 cm column) for the PO1 consistency test, case 2.

Reads only the per-cine npz files of the one full run (training/results/po1_mass/cines, code 46e00e2).
It does not re-run any processing. Before it draws, it recomputes S1 for every model from the same
curves and checks it against po1_result.json, so the figure and Table 6 cannot drift apart.

    python -m training.po1_mass.figures_journal
Writes PNG (600 dpi) and PDF to training/results/po1_mass/figures_journal/ and PNG copies to docs/img/po1/.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from training.nunes.plot_style_journal import (BLACK, DATA_LW, GRAY, GRID_COLOR, RED,  # noqa: E402
                                               SINGLE_COL_CM, inline_label, journal_figure,
                                               journal_rcparams, save_journal, style_axis_journal)
from training.po1_mass import DT_S, PRIMARY, RESULTS_DIR  # noqa: E402
from training.po1_mass import cine_pass as cp  # noqa: E402
from training.po1_mass.run import MODEL_KEY, aligned_mass, windows  # noqa: E402

OUT_DIR = Path(RESULTS_DIR) / "figures_journal"
DOC_IMG = Path(__file__).resolve().parents[2] / "docs" / "img" / "po1"
_NAME = re.compile(r"case(\d+)_(\d+)bar_DEG(\d+)_(\d+)\.npz$")
US = DT_S * 1e6
STYLE = {"none": dict(color=BLACK, ls="-"), "a2": dict(color=RED, ls="-")}
TEXT = {"none": "uncorrected", "a2": "proposed"}


def load_case(case: int) -> dict:
    """{pressure: {view: [cine dict]}} from the stored npz files of one case."""
    data: dict = {}
    for p in sorted((Path(RESULTS_DIR) / "cines").glob(f"case{case}_*bar_DEG*_*.npz")):
        m = _NAME.search(p.name)
        if not m or ".part" in p.name:
            continue
        _, pressure, view, _ = (int(x) for x in m.groups())
        data.setdefault(pressure, {}).setdefault(view, []).append(cp.load_pass(p))
    return data


def curves(cd: dict, width_us: float) -> dict:
    """View CV(t), mean mass M(t) and the windows for none / nunes / a2."""
    win = windows(cd, width_us)
    out = {"win": win}
    for m, key in MODEL_KEY.items():
        arr = aligned_mass(cd, key)
        n = max(a.shape[1] for a in arr.values())
        mv = np.full((len(arr), n), np.nan)
        for i, a in enumerate(arr.values()):
            mv[i, : a.shape[1]] = np.nanmean(a, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            cv = np.nanstd(mv, axis=0, ddof=1) / np.nanmean(mv, axis=0)
        out[m] = {"cv": cv, "mass": np.nanmean(mv, axis=0)}
    return out


def check_against_json(cur: dict, result: dict) -> None:
    """S1 = median of CV over W1 must equal the stored value of the run."""
    for p, c in cur.items():
        lo, hi = c["win"]["W1"]
        for m in MODEL_KEY:
            s1 = float(np.nanmedian(c[m]["cv"][lo: hi + 1]))
            ref = result["decision"]["conditions"][f"case{PRIMARY['case']}_{p}bar"]["p1"][m]["S1"]
            if not np.isclose(s1, ref, rtol=1e-9, atol=1e-12):
                raise RuntimeError(f"{p} bar {m}: S1 from curves {s1:.6g} != stored {ref:.6g}")


def _stop(c) -> int:
    return c["win"]["X"] + 3


def fig_cv(cur: dict) -> plt.Figure:
    ps = sorted(cur)
    fig, axes = journal_figure(plt, width_cm=SINGLE_COL_CM, height_cm=4.3 * len(ps) + 1.2,
                               nrows=len(ps), ncols=1, sharex=True)
    for k, (ax, p) in enumerate(zip(axes, ps)):
        c = cur[p]
        lo, hi = c["win"]["W1"]
        ax.axvspan(lo * US, hi * US, color=GRID_COLOR, lw=0, zorder=0)
        stop = _stop(c)
        t = np.arange(stop) * US
        for m in ("none", "a2"):
            ax.plot(t, 100 * c[m]["cv"][:stop], lw=DATA_LW, **STYLE[m])
            s1 = float(np.nanmedian(c[m]["cv"][lo: hi + 1]))
            ax.hlines(100 * s1, lo * US, hi * US, colors=STYLE[m]["color"], linestyles=":", lw=1.0)
        ax.set_ylim(0, 8)
        ax.set_xlim(0, 2900)
        inline_label(ax, 0.03 * 2900, 7.2, f"({'abc'[k]}) {p} bar", va="center")
        style_axis_journal(ax, ylabel="View CV (%)")
    inline_label(axes[0], 1650, 6.6, TEXT["a2"], color=RED)
    inline_label(axes[0], 1650, 5.4, TEXT["none"], color=BLACK)
    style_axis_journal(axes[-1], xlabel="Time after SOI (µs)", ylabel="View CV (%)")
    return fig


def fig_mass(cur: dict) -> plt.Figure:
    ps = sorted(cur)
    fig, axes = journal_figure(plt, width_cm=SINGLE_COL_CM, height_cm=4.3 * len(ps) + 1.2,
                               nrows=len(ps), ncols=1, sharex=True)
    for k, (ax, p) in enumerate(zip(axes, ps)):
        c = cur[p]
        stop = _stop(c)
        t = np.arange(stop) * US
        for m in ("none", "a2"):
            ax.plot(t, c[m]["mass"][:stop], lw=DATA_LW, **STYLE[m])
        ax.axvline(c["win"]["eoi_rel"] * US, color=GRAY, ls="--", lw=1.0)
        ax.set_xlim(0, 2900)
        top = 1.15 * float(np.nanmax(c["a2"]["mass"][:stop]))
        ax.set_ylim(0, top)
        inline_label(ax, 0.97 * 2900, 0.9 * top, f"({'abc'[k]}) {p} bar", ha="right")
        inline_label(ax, c["win"]["eoi_rel"] * US + 60, 0.12 * top, "EOI", color=GRAY)
        style_axis_journal(ax, ylabel="$M$ (mm$^2$)")
    c = cur[ps[-1]]
    end = _stop(c) - 1
    for m, dy in (("a2", 0.0), ("none", 0.0)):
        inline_label(axes[-1], end * US + 60, float(c[m]["mass"][end]) + dy, TEXT[m], color=STYLE[m]["color"])
    style_axis_journal(axes[-1], xlabel="Time after SOI (µs)", ylabel="$M$ (mm$^2$)")
    return fig


def _save(fig, name: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_IMG.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    save_journal(fig, str(png))
    fig.savefig(OUT_DIR / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    shutil.copy2(png, DOC_IMG / png.name)
    return [png, OUT_DIR / f"{name}.pdf", DOC_IMG / png.name]


def main() -> list[Path]:
    result = json.loads((Path(RESULTS_DIR) / "po1_result.json").read_text(encoding="utf-8"))
    widths = {int(k): float(v) for k, v in result["widths_us"].items()}
    data = load_case(PRIMARY["case"])
    cur = {p: curves(data[p], widths[p]) for p in PRIMARY["pressures"]}
    check_against_json(cur, result)
    journal_rcparams(plt)
    files = _save(fig_cv(cur), "po1_view_cv_case2") + _save(fig_mass(cur), "po1_mass_case2")
    for f in files:
        print(f)
    return files


if __name__ == "__main__":
    main()
