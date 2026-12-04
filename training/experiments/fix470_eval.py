"""Refit a2_mlp with the ID 470 fix and compare it with the shipped model on the check runs of 2026-12-04.

    python -m training.experiments.fix470_eval

Fit: training.a2.mlp.fit_frame on merge.training_frame(include_selection=True, csv_fixes=True) (16 192 rows,
8 values of ID 470 replaced by the re-extracted image values), final-fit seed = training.data.SEED (as shipped).
Staged (not shipped) to training/results/a2/mlp_fix470/mlp.npz.
Check runs K01-K04 (training/results/check_20261204/runs.json, 1 mm ROI) are scored for both models with the
run-time curve rules (a1.assemble_curve). They were not used for fitting. V2c, V2d and G are not read.
Output: training/results/experiments/fix470_eval.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sprayod.a1 import assemble_curve, condition_ratio
from sprayod.domain import Condition
from sprayod.engine import Corrector
from training.a2 import merge
from training.a2.mlp import fit_frame, mlp_inputs, write_npz
from training.a2.refit import CSV_COLUMNS, ratios_for_frame
from training.data import SEED
from training.lut import TABLE_AXES_S1

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "check_20261204" / "runs.json"
STAGE = ROOT / "training" / "results" / "a2" / "mlp_fix470"
OUT = ROOT / "training" / "results" / "experiments" / "fix470_eval.json"


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame = merge.training_frame(include_selection=True, csv_fixes=True)[CSV_COLUMNS].reset_index(drop=True)
    ratios = ratios_for_frame(frame)
    t0 = time.perf_counter()
    fit = fit_frame(frame, ratios, SEED, device)
    STAGE.mkdir(parents=True, exist_ok=True)
    sha = write_npz(fit, STAGE / "mlp.npz", TABLE_AXES_S1["tau_meas"])
    axis = np.asarray(TABLE_AXES_S1["tau_meas"], float)
    shipped = Corrector()
    rows = []
    for r in json.loads(RUNS.read_text(encoding="utf-8")):
        if r["cond"] == "F470":
            continue
        ha, n, d = r["half_angle_deg"], r["f_stop"], r["diameter_um"]
        m = np.asarray(r["measured_od_roi1mm"], float)
        t = np.asarray(r["true_od"], float)
        Xq = np.column_stack([np.full((axis.size, 3), [ha, n, d]), axis])
        R = condition_ratio(ha, n, d)
        curve = assemble_curve(axis, fit.predict_resid(mlp_inputs(Xq, np.full(axis.size, R))), R)
        p_fix = np.interp(m, axis, curve)
        p_old = shipped.correct(m, Condition(ha, n, d)).tau_true
        rows.append({"cond": r["cond"], "range": r["range"], "true_od": t.tolist(), "tau_meas": m.tolist(),
                     "shipped": p_old.round(4).tolist(), "fix470": p_fix.round(4).tolist()})
    def rmse(key, sel=lambda x: True):
        e = np.concatenate([np.asarray(x[key]) - np.asarray(x["true_od"]) for x in rows if sel(x)])
        return float(np.sqrt(np.mean(e ** 2)))
    doc = {"stage": str(STAGE), "mlp_sha256": sha, "best_epochs": fit.best_epochs, "seconds": time.perf_counter() - t0,
           "rmse": {k: {"all": rmse(k), "collimated_K01_K02": rmse(k, lambda x: x["cond"] in ("K01", "K02")),
                        "diffuse_K03_K04": rmse(k, lambda x: x["cond"] in ("K03", "K04"))} for k in ("shipped", "fix470")},
           "runs": rows}
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc["rmse"], indent=1))
    for x in rows:
        print(x["cond"], x["range"], "true/meas", " ".join(f"{a / b:.3f}" for a, b in zip(x["true_od"], x["tau_meas"])))
        print("   shipped ", " ".join(f"{a / b:.3f}" for a, b in zip(x["shipped"], x["tau_meas"])))
        print("   fix470  ", " ".join(f"{a / b:.3f}" for a, b in zip(x["fix470"], x["tau_meas"])))


if __name__ == "__main__":
    main()
