"""V2e evaluation: hold-out test of the ID 470-corrected a2_mlp model (protocol.json, fixed 2026-12-04 before any run).

    python -m training.v2e.evaluate [--partial] [--runs PATH] [--out PATH]

Methods (each scored once): (a) fix470 export (training/results/a2/mlp_fix470_export, sha256 fcf607...),
(b) shipped a2_mlp (src/sprayod/models, sha256 73b918...), (e) physics only (shipped card and tau axis,
Corrector path, zero residual: a1.assemble_curve(axis, 0, R)), none (tau_meas, reported only).

Primary metric: overall RMSE of tau_true, central 1 mm ROI (measured_od_roi1mm). The 60 % ROI is reported too.
Decision rule (protocol): ship (a) unless the paired condition-bootstrap 95 % CI of RMSE(a) - RMSE(b) lies
entirely above 0. "Better" is claimed only if the CI lies entirely below 0. Bootstrap: 2000 resamples of the
24 conditions, seed 20261204, both RMSEs on the same resample.

Trusted range of (a): the V2c tau_meas bin rule, with its values copied here as constants (edges 0,1,2,4,6,8;
RMSE <= 0.13185121558963528; contiguous from the lowest bin). No V2c, V2d or G file is opened.

Single full run: run names must start with VAL2E_; an existing full result is never overwritten unless
--force-rerun is given (must then be disclosed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sprayod import a1
from sprayod.engine import Corrector
from training.v2b.evaluate import _metrics, _predict, _rows, card_trusted, validate_runs
from training.v2d.evaluate import TRUE_BINS, _rmse_bins, bootstrap_diff

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2e" / "v2e_runs.json"
OUT = ROOT / "training" / "results" / "v2e" / "v2e_eval.json"
OUT_PARTIAL = ROOT / "training" / "results" / "v2e" / "v2e_eval_partial.json"
PROTOCOL = Path(__file__).with_name("protocol.json")
FIX_MODEL = ROOT / "training" / "results" / "a2" / "mlp_fix470_export"
CRITERIA = {"tau_meas_bins": [0, 1, 2, 4, 6, 8], "primary_rmse_max": 0.13185121558963528}
N_FULL = 48
KEYS = ("measured_od_roi1mm", "measured_od")
IDS = ("a", "b", "e")
BOOT_SEED = 20261204


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PhysicsOnly(Corrector):
    """Shipped a2_mlp card and tau axis, zero residual: curve = a1.assemble_curve(axis, 0, R)."""

    def _curve(self, cond):
        axis = self.mlp.tau_axis
        return axis, a1.assemble_curve(axis, np.zeros_like(axis), self._ratio(cond))


def build_methods() -> dict:
    proto = {m["id"]: m for m in json.loads(PROTOCOL.read_text(encoding="utf-8"))["methods"]}
    m = {"a": Corrector(model_dir=FIX_MODEL), "b": Corrector(), "e": PhysicsOnly()}
    for k in ("a", "b"):
        if m[k].engine != "a2_mlp" or m[k].model_sha256 != proto[k]["sha256"]:
            raise SystemExit(f"method {k}: engine {m[k].engine}, sha256 {m[k].model_sha256} != protocol {proto[k]['sha256']}")
    return m


def method_metrics(rows: dict, pred: np.ndarray, oos: np.ndarray) -> dict:
    out = _metrics(rows, pred, CRITERIA)
    err = pred - rows["true"]
    out["by_true_bin"] = _rmse_bins(err, rows["true"], TRUE_BINS)
    hi = rows["true"] >= 1.0
    out["relative_rmse_true_ge_1"] = float(np.sqrt(np.mean((err[hi] / rows["true"][hi]) ** 2))) if hi.any() else None
    out["per_condition"] = {str(c): {"n": int((rows["cond"] == c).sum()),
                                     "rmse": float(np.sqrt(np.mean(err[rows["cond"] == c] ** 2))),
                                     "bias": float(np.mean(err[rows["cond"] == c]))}
                            for c in sorted(set(rows["cond"]))}
    out["out_of_support_points"] = int(oos.sum())
    return out


def decision(errs: dict, cond: np.ndarray, rmse: dict, n: int = 2000, seed: int = BOOT_SEED) -> dict:
    boot = bootstrap_diff(errs["a"], errs["b"], cond, n, seed)
    lo, hi = boot["ci95"]
    ship = not lo > 0
    claim = "better" if hi < 0 else ("worse" if lo > 0 else "no claim (CI includes 0)")
    return {"rmse_a": rmse["a"], "rmse_b": rmse["b"], "diff": rmse["a"] - rmse["b"], "bootstrap": boot,
            "ship_a": ship, "claim_a_vs_b": claim}


def evaluate_key(runs: list[dict], key: str, methods: dict, boot_n: int = 2000) -> dict:
    rows = _rows(runs, key)
    res, errs = {}, {}
    for k in IDS:
        p, oos = _predict(methods[k], runs, key)
        res[k] = method_metrics(rows, p, oos)
        errs[k] = p - rows["true"]
    res["none"] = method_metrics(rows, rows["meas"], np.zeros(rows["meas"].size, bool))
    rmse = {k: res[k]["overall"]["rmse"] for k in IDS}
    t = res["a"]["trusted_tau_meas_max"]
    return {"key": key, "methods": res, "decision": decision(errs, rows["cond"], rmse, boot_n),
            "a_trusted_tau_meas_max": t, "a_card_trusted_tau_meas_max": card_trusted(t, CRITERIA["tau_meas_bins"])}


def check_runs(runs: list[dict], partial: bool) -> None:
    if not runs:
        raise SystemExit("no runs recorded")
    if any(r.get("set") != "V2e" for r in runs):
        raise SystemExit("runs file holds non-V2e runs")
    if len(runs) < N_FULL and not partial:
        raise SystemExit(f"only {len(runs)} of {N_FULL} V2e runs recorded; refusing to score (use --partial)")
    bad = [r.get("name") for r in runs if not str(r.get("name", "")).startswith("VAL2E_")]
    if bad:
        raise SystemExit(f"run names must start with VAL2E_ (got {bad[:3]})")
    for key in KEYS:
        if any(key not in r for r in runs):
            raise SystemExit(f"every run needs {key}")
    validate_runs(runs)


def evaluate(runs_path: Path = RUNS, partial: bool = False, methods: dict | None = None, boot_n: int = 2000) -> dict:
    runs_path = Path(runs_path)
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    check_runs(runs, partial)
    methods = methods if methods is not None else build_methods()
    return {
        "set": "V2e", "partial": len(runs) < N_FULL, "runs": len(runs), "points": 8 * len(runs),
        "conditions": len({r["cond"] for r in runs}), "protocol_sha256": _sha(PROTOCOL),
        "model_sha256": {k: methods[k].model_sha256 for k in IDS}, "criteria_constants": CRITERIA,
        "physics_only": "shipped card and tau axis, Corrector path with zero residual: a1.assemble_curve(axis, 0, R)",
        "primary": evaluate_key(runs, "measured_od_roi1mm", methods, boot_n),
        "secondary_60pct": evaluate_key(runs, "measured_od", methods, boot_n),
    }


def _print(out: dict) -> None:
    tag = " (PARTIAL)" if out["partial"] else ""
    print(f"V2e{tag}: {out['runs']} runs, {out['points']} points, {out['conditions']} conditions")
    for name in ("primary", "secondary_60pct"):
        r = out[name]
        print(f"--- {name} ({r['key']})")
        for k in IDS + ("none",):
            m = r["methods"][k]
            print(f"  {k}: RMSE {m['overall']['rmse']:.4f}  MAE {m['overall']['mae']:.4f}  "
                  f"bias {m['overall']['bias']:+.4f}  oos {m['out_of_support_points']}  "
                  f"trusted {m['trusted_tau_meas_max']}")
        d = r["decision"]
        lo, hi = d["bootstrap"]["ci95"]
        print(f"  RMSE(a)-RMSE(b) {d['diff']:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] -> ship (a): {d['ship_a']}; "
              f"claim: {d['claim_a_vs_b']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.v2e.evaluate")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force-rerun", action="store_true")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = OUT_PARTIAL if a.partial else OUT
    if a.out.exists() and not a.force_rerun and not json.loads(a.out.read_text(encoding="utf-8")).get("partial", True):
        raise SystemExit(f"{a.out} already holds a full V2e result; the protocol allows one scoring")
    if a.force_rerun:
        print("WARNING: --force-rerun: the V2e protocol allows ONE full scoring; this rerun must be disclosed.")
    out = evaluate(a.runs, a.partial)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    _print(out)


if __name__ == "__main__":
    main()
