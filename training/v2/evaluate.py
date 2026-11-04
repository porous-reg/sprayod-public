"""V2 metrics: shipped LUT on the 48 off-grid web runs vs the V1 hold-out RMSE.

    python -m training.v2.evaluate     # writes training/results/v2/v2_eval.json

Pass criterion (spec section 4): RMSE <= 1.5 x V1 LUT hold-out RMSE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sprayod.domain import FLAG_OUT_OF_SUPPORT, Condition
from sprayod.engine import Corrector

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2" / "v2_runs.json"
V1 = ROOT / "training" / "results" / "v1_lut_eval.json"
OUT = ROOT / "training" / "results" / "v2" / "v2_eval.json"
FACTOR = 1.5


def _stats(err: np.ndarray) -> dict:
    return {"n": int(err.size), "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "max_abs": float(np.max(np.abs(err)))}


def evaluate() -> dict:
    runs = json.loads(RUNS.read_text(encoding="utf-8"))
    v1_rmse = json.loads(V1.read_text(encoding="utf-8"))["lut_holdout"]["rmse"]
    corr = Corrector()
    rows = []
    for r in runs:
        cond = Condition(r["half_angle_deg"], r["f_stop"], r["diameter_um"])
        res = corr.correct(np.asarray(r["measured_od"], dtype=np.float64), cond)
        for meas, pred, true, flag in zip(r["measured_od"], res.tau_true, r["true_od"], res.flags):
            rows.append((r["cond"], r["range"], meas, float(pred), true, bool(flag & FLAG_OUT_OF_SUPPORT)))
    cond_ids = np.array([x[0] for x in rows])
    rng = np.array([x[1] for x in rows])
    meas, pred, true, oos = (np.array([x[i] for x in rows]) for i in (2, 3, 4, 5))
    err = pred - true
    out = {
        "runs": len(runs), "points": len(rows),
        "v1_lut_holdout_rmse": v1_rmse, "threshold": FACTOR * v1_rmse,
        "lut": _stats(err),
        "lut_in_support": _stats(err[~oos]),
        "out_of_support_points": int(oos.sum()),
        "no_correction": _stats(meas - true),
        "by_range": {f"range{k}": _stats(err[rng == k]) for k in (1, 2)},
        "by_condition": {c: _stats(err[cond_ids == c]) for c in sorted(set(cond_ids))},
        "model_sha256": corr.model_sha256,
    }
    out["pass"] = out["lut"]["rmse"] <= out["threshold"]
    return out


def main() -> None:
    out = evaluate()
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    worst = sorted(out["by_condition"].items(), key=lambda kv: -kv[1]["rmse"])[:5]
    print(json.dumps({k: out[k] for k in ("runs", "points", "v1_lut_holdout_rmse", "threshold", "lut",
                                         "lut_in_support", "out_of_support_points", "no_correction",
                                         "by_range", "pass")}, indent=1))
    print("worst conditions:", [(c, round(s["rmse"], 4)) for c, s in worst])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
