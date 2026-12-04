"""V3 metrics: measured OD at z' vs the re-extracted z = 1230 mm reference of the same grid condition.

    python -m training.v3.evaluate     # writes training/results/v3/v3_eval.json

Pass criterion (spec section 1): per-configuration mean |measured OD difference| <= V1 LUT hold-out RMSE.
The two repeat runs give the Monte Carlo noise level; the shipped LUT is applied to both sides as a
supplementary true-OD view (same theta_c, so the same correction).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sprayod.domain import Condition
from sprayod.engine import Corrector

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v3" / "v3_runs.json"
V1 = ROOT / "training" / "results" / "v1_lut_eval.json"
OUT = ROOT / "training" / "results" / "v3" / "v3_eval.json"


def _stats(diff: np.ndarray) -> dict:
    return {"n": int(diff.size), "mae": float(np.mean(np.abs(diff))), "bias": float(np.mean(diff)),
            "max_abs": float(np.max(np.abs(diff))), "rmse": float(np.sqrt(np.mean(diff**2)))}


def evaluate() -> dict:
    runs = json.loads(RUNS.read_text(encoding="utf-8"))
    v1_rmse = json.loads(V1.read_text(encoding="utf-8"))["lut_holdout"]["rmse"]
    refs = {(r["group"], r["range"]): r for r in runs if r.get("kind") == "reference"}
    cfgs = [r for r in runs if r.get("kind") == "config"]
    corr = Corrector()

    def tau(r: dict) -> np.ndarray:
        cond = Condition(r["half_angle_deg"], r["f_stop"], r["diameter_um"])
        return corr.correct(np.asarray(r["measured_od"], dtype=np.float64), cond).tau_true

    by_config: dict = {}
    for r in cfgs:
        ref = refs[(r["group"], r["range"])]
        d_meas = np.asarray(r["measured_od"]) - np.asarray(ref["measured_od"])
        d_true = tau(r) - tau(ref)
        c = by_config.setdefault(r["config"], {"group": r["group"], "z_mm": r["z_mm"], "z_ratio": r["z_mm"] / 1230,
                                              "lens_diam_mm": r["lens_diam_mm"], "meas": [], "true": [], "ranges": {}})
        c["meas"].append(d_meas)
        c["true"].append(d_true)
        c["ranges"][f"range{r['range']}"] = {"sim_id": r["sim_id"], "ref_sim_id": ref["sim_id"],
                                             "I0_ratio": r["I0"] / ref["I0"], **_stats(d_meas)}
    for c in by_config.values():
        meas, true = np.concatenate(c.pop("meas")), np.concatenate(c.pop("true"))
        c["measured_od"], c["corrected_true_od"] = _stats(meas), _stats(true)
        c["pass"] = c["measured_od"]["mae"] <= v1_rmse

    noise = {}
    for r in runs:
        if r.get("kind") == "repeat_reference":
            noise[r["cond"]] = _stats(np.asarray(r["measured_od"]) - np.asarray(r["template_reextracted_od"]))
    all_meas = np.concatenate([np.asarray(r["measured_od"]) - np.asarray(refs[(r["group"], r["range"])]["measured_od"])
                               for r in cfgs])
    by_z = {}
    for z in sorted({c["z_mm"] for c in by_config.values()}):
        sel = [c["measured_od"]["mae"] for c in by_config.values() if c["z_mm"] == z]
        by_z[f"z{int(z)}"] = {"configs": len(sel), "mean_mae": float(np.mean(sel)), "max_mae": float(np.max(sel))}
    out = {"configs": len(by_config), "runs": len(cfgs), "threshold_v1_lut_holdout_rmse": v1_rmse,
           "all_measured_od": _stats(all_meas), "noise_repeat": noise, "by_z": by_z,
           "by_config": by_config, "model_sha256": corr.model_sha256}
    out["pass"] = all(c["pass"] for c in by_config.values())
    return out


def main() -> None:
    out = evaluate()
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("configs", "runs", "threshold_v1_lut_holdout_rmse", "all_measured_od",
                                         "noise_repeat", "by_z", "pass")}, indent=1))
    for k, c in sorted(out["by_config"].items(), key=lambda kv: -kv[1]["measured_od"]["mae"]):
        print(f"{k:<10} meas MAE {c['measured_od']['mae']:.4f} max {c['measured_od']['max_abs']:.4f} "
              f"bias {c['measured_od']['bias']:+.4f} | corrected MAE {c['corrected_true_od']['mae']:.4f} "
              f"max {c['corrected_true_od']['max_abs']:.4f} {'PASS' if c['pass'] else 'FAIL'}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
