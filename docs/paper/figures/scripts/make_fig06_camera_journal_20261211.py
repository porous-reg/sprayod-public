"""Fig. 6: equivalence of camera geometries with the same collection half-angle (Section 3.3, Table 5).

(a) mean absolute difference of tau_meas to the reference camera versus working distance z, five
conditions G1-G5, with the Monte Carlo noise of tau_meas (two repeated runs, shaded); (b) the same after correction (tau_true),
with the MAE of the model on the final test set. Data: training/results/v3/v3_runs.json (tau_meas pairs) and
v3_eval.json (noise repeats); tau_true is recomputed here with the released model (sprayod Corrector), because
the tau_true values in v3_eval.json come from an older model. AO width 8.3 cm.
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
from plot_style_journal import (BLACK, GRAY, MARKER_EDGE_LW, MARKER_SIZE, RED, DATA_LW, FONT_SIZE_ANNOT,
                                journal_figure, journal_rcparams, save_journal, style_axis_journal)

AO_COL_CM = 8.3
ROOT = HERE.parents[3]
MODEL_MAE = 0.102  # MAE of the model on V2d (Section 3.3 text)
MARKERS = {"G1": "o", "G2": "s", "G3": "^", "G4": "D", "G5": "v"}


def released_model_errors() -> dict:
    """Per (group, z): (MAE of tau_meas difference, MAE of tau_true difference), released model."""
    from sprayod.domain import Condition
    from sprayod.engine import Corrector
    runs = json.loads((ROOT / "training/results/v3/v3_runs.json").read_text(encoding="utf-8"))
    refs = {(r["group"], r["range"]): r for r in runs if r.get("kind") == "reference"}
    corr = Corrector()
    print("model", corr.engine, corr.model_sha256[:16])

    def tau(r: dict) -> np.ndarray:
        cond = Condition(r["half_angle_deg"], r["f_stop"], r["diameter_um"])
        return corr.correct(np.asarray(r["measured_od"], float), cond).tau_true.astype(float)

    acc: dict = {}
    for r in runs:
        if r.get("kind") != "config":
            continue
        ref = refs[(r["group"], r["range"])]
        a = acc.setdefault((r["group"], r["z_mm"]), ([], []))
        a[0].append(np.asarray(r["measured_od"], float) - np.asarray(ref["measured_od"], float))
        a[1].append(tau(r) - tau(ref))
    return {k: (float(np.mean(np.abs(np.concatenate(m)))), float(np.mean(np.abs(np.concatenate(t)))))
            for k, (m, t) in acc.items()}


def main() -> None:
    ev = json.loads((ROOT / "training/results/v3/v3_eval.json").read_text(encoding="utf-8"))
    err = released_model_errors()
    noise = [v["mae"] for v in ev["noise_repeat"].values()]
    journal_rcparams(plt)
    fig, (ax1, ax2) = journal_figure(plt, width_cm=AO_COL_CM, height_cm=13.0, nrows=2, ncols=1, sharex=True)
    for g, mk in MARKERS.items():
        rows = sorted((z, m, t) for (gg, z), (m, t) in err.items() if gg == g)
        z, m1, m2 = map(np.array, zip(*rows))
        for ax, m in ((ax1, m1), (ax2, m2)):
            ax.plot(z, m, mk + "-", color=BLACK, mfc="white", ms=MARKER_SIZE, mew=MARKER_EDGE_LW, lw=0.9,
                    label=g if ax is ax1 else None)
    ax1.axhspan(min(noise), max(noise), color=GRAY, alpha=0.25, lw=0)
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=FONT_SIZE_ANNOT,
               handlelength=1.2, columnspacing=0.5, handletextpad=0.2)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 0.3)
        ax.set_xlim(300, 4200)
    ax1.text(4000, 0.15, "shaded: Monte Carlo noise", color=GRAY, fontsize=FONT_SIZE_ANNOT, ha="right", va="center")
    ax2.axhline(MODEL_MAE, color=RED, ls="--", lw=1.0)
    ax2.text(4000, MODEL_MAE * 1.3, "MAE of the model (V2d)", color=RED, fontsize=FONT_SIZE_ANNOT, ha="right")
    ax2.set_xticks([400, 800, 2000, 3000])
    ax2.set_xticklabels(["400", "800", "2000", "3000"])
    ax2.minorticks_off()
    ax1.minorticks_off()
    style_axis_journal(ax1, ylabel="MAE of $\\tau_{meas}$")
    style_axis_journal(ax2, xlabel="Working distance, $z$ (mm)", ylabel="MAE of $\\tau_{true}$")
    ax1.text(0.03, 0.95, "(a)", transform=ax1.transAxes, va="top", fontsize=12)
    ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes, va="top", fontsize=12)
    out = HERE.parent / "out" / "fig06_camera.png"
    save_journal(fig, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
