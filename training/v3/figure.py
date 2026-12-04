"""V3 figures: measured OD difference vs z'/1230, and the difference by tau range.

    python -m training.v3.figure     # reads v3_runs.json + v3_eval.json, writes PNGs to training/results/v3/

Fig 1: per-configuration mean signed difference (marker) with min/max of the 16 points (bar), one line
per grid condition, with the pass threshold (+-V1 LUT RMSE) and the repeat-run noise band.
Fig 2: |difference| by reference measured-OD bin (all 320 points), mean and max.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from training.v3.plot_style import (MARKER_SIZE, PLOT_DPI, PLOT_LINEWIDTH, add_legend, apply_plot_rcparams,
                                    style_axis, styled_figure)

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "training" / "results" / "v3"
COLORS = {"G1": "tab:blue", "G2": "tab:orange", "G3": "tab:green", "G4": "tab:purple", "G5": "tab:red"}
BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 99.0)]


def _diffs(runs: list[dict]) -> dict:
    refs = {(r["group"], r["range"]): r for r in runs if r.get("kind") == "reference"}
    out: dict = {}
    for r in runs:
        if r.get("kind") != "config":
            continue
        ref = refs[(r["group"], r["range"])]
        d = np.asarray(r["measured_od"]) - np.asarray(ref["measured_od"])
        e = out.setdefault(r["config"], {"group": r["group"], "z": r["z_mm"], "d": [], "ref": []})
        e["d"].append(d)
        e["ref"].append(np.asarray(ref["measured_od"]))
    for e in out.values():
        e["d"], e["ref"] = np.concatenate(e["d"]), np.concatenate(e["ref"])
    return out


def by_tau(diffs: dict) -> list[dict]:
    d = np.concatenate([e["d"] for e in diffs.values()])
    ref = np.concatenate([e["ref"] for e in diffs.values()])
    rows = []
    for lo, hi in BINS:
        m = (ref >= lo) & (ref < hi)
        if m.any():
            rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "mae": float(np.mean(np.abs(d[m]))),
                         "bias": float(np.mean(d[m])), "max_abs": float(np.max(np.abs(d[m])))})
    return rows


def main() -> None:
    runs = json.loads((RES / "v3_runs.json").read_text(encoding="utf-8"))
    ev = json.loads((RES / "v3_eval.json").read_text(encoding="utf-8"))
    thr = ev["threshold_v1_lut_holdout_rmse"]
    noise = max(v["rmse"] for v in ev["noise_repeat"].values())
    diffs = _diffs(runs)

    apply_plot_rcparams(plt)
    fig, ax = styled_figure(plt)
    ax.axhspan(-noise, noise, color="0.85", zorder=0, label="Repeat noise (RMS)")
    for s in (1, -1):
        ax.axhline(s * thr, color="k", ls="--", lw=PLOT_LINEWIDTH, label="Pass limit" if s > 0 else None)
    ax.axhline(0, color="0.4", lw=1.5)
    offs = {"G1": -0.04, "G2": -0.02, "G3": 0.0, "G4": 0.02, "G5": 0.04}
    for g in sorted(COLORS):
        es = sorted((e for e in diffs.values() if e["group"] == g), key=lambda e: e["z"])
        x = np.array([e["z"] / 1230 for e in es]) * (1 + offs[g])
        y = np.array([e["d"].mean() for e in es])
        lo = y - np.array([e["d"].min() for e in es])
        hi = np.array([e["d"].max() for e in es]) - y
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", color=COLORS[g], ms=MARKER_SIZE / 2, lw=PLOT_LINEWIDTH,
                    capsize=5, elinewidth=2, label=g)
    ax.set_xscale("log")
    ax.set_xticks([400 / 1230, 800 / 1230, 1, 2000 / 1230, 3000 / 1230])
    ax.set_xticklabels(["0.33", "0.65", "1", "1.63", "2.44"])
    ax.set_ylim(-0.12, 0.30)
    style_axis(ax, "z' / 1230 mm", "Measured OD difference")
    add_legend(ax, location="upper left")
    fig.savefig(RES / "v3_diff_vs_z.png", dpi=PLOT_DPI)
    plt.close(fig)

    rows = by_tau(diffs)
    fig, ax = styled_figure(plt)
    xc = [(r["lo"] + min(r["hi"], r["lo"] + 0.5)) / 2 for r in rows]
    ax.plot(xc, [r["mae"] for r in rows], "o-", color="tab:blue", ms=MARKER_SIZE / 2, lw=PLOT_LINEWIDTH,
            label="Mean |diff|")
    ax.plot(xc, [r["max_abs"] for r in rows], "s-", color="tab:red", ms=MARKER_SIZE / 2, lw=PLOT_LINEWIDTH,
            label="Max |diff|")
    ax.axhline(thr, color="k", ls="--", lw=PLOT_LINEWIDTH, label="Pass limit")
    ax.set_ylim(0, 0.13)
    style_axis(ax, "Reference measured OD", "|Measured OD difference|")
    add_legend(ax, location="upper left")
    fig.savefig(RES / "v3_diff_by_tau.png", dpi=PLOT_DPI)
    plt.close(fig)

    (RES / "v3_by_tau.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(f"OD {r['lo']:.1f}-{r['hi']:.1f}: n {r['n']:3d} MAE {r['mae']:.4f} bias {r['bias']:+.4f} "
              f"max {r['max_abs']:.4f}")
    print(f"wrote {RES}")


if __name__ == "__main__":
    main()
