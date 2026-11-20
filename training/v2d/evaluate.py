"""V2d SOTA evaluation: five methods on the 48 V2d runs, one paired condition bootstrap.

    python -m training.v2d.evaluate [--partial] [--runs PATH] [--out PATH]

Frozen protocol: training/v2d/protocol.json (spec docs/superpowers/specs/2026-11-20-a2-mlp-addendum.md section 3).
Methods (each scored once): (a) shipped MLP, (b) post-AL ET table (tests/data/a1_model, ac565e1),
(c) S1 ET table (git 90662e0, written to a cache folder at run time, sha256 checked),
(d) v1 model (tests/data/v1_model), (e) physics only.

Physics only (e): the S1 model card and tau axis, with the same runtime path as the other engines
(Corrector._curve, np.interp of the curve at each measured pixel, same support flags) and a ZERO residual:
curve = a1.assemble_curve(axis, zeros, R). It is the Corrector class with the residual replaced by zeros.

Metrics (primary key measured_od_roi1mm, secondary measured_od, both reported): overall RMSE/MAE/bias, RMSE by
tau_true bin and by tau_meas bin (criteria edges), relative RMSE (tau_true >= 1), by range, per condition,
mass closure, out-of-support count.

SOTA rule: (a) has the lowest overall RMSE AND the paired condition bootstrap (2000 resamples of the conditions with
replacement, seed 20261120, both RMSEs on the same resample) 95 % CI of RMSE(a) - RMSE(best other) is below 0
(upper bound < 0). "Best other" is fixed at the point-estimate argmin of overall RMSE, not chosen per resample.
Verdict printed as "SOTA" or "not SOTA". The trusted range of (a) is reported only; the card
is not edited.

Single full run: every run name must start with VAL2D_; --partial results go to v2d_eval_partial.json; an existing
full (non-partial) output is never overwritten unless --force-rerun is given (loud warning).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from sprayod import a1
from sprayod.engine import Corrector
from training.v2b.evaluate import (V1_MODEL, _metrics, _predict, _rows, bin_index, card_trusted,  # noqa: F401
                                   trusted_range, validate_runs)

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2d" / "v2d_runs.json"
OUT = ROOT / "training" / "results" / "v2d" / "v2d_eval.json"
OUT_PARTIAL = ROOT / "training" / "results" / "v2d" / "v2d_eval_partial.json"
CRITERIA = ROOT / "training" / "v2c" / "criteria.json"
PROTOCOL = Path(__file__).with_name("protocol.json")
S1_CACHE = ROOT / "training" / "results" / "v2d" / "models" / "s1"
POST_AL_MODEL = ROOT / "tests" / "data" / "a1_model"
POST_AL_LUT_SHA = "5c9181ac017a87bb3653e755230ebc8f4c78a1436945d1df19b8068f0a12b8a1"
S1_COMMIT = "90662e0"
S1_LUT_SHA = "6272ab82db1fe64976cb43176503f0a5246a5169d1676c6626c3ffd59aadc774"
N_FULL = 48
TRUE_BINS = [0, 1, 2, 4, 6, 8]
KEYS = ("measured_od_roi1mm", "measured_od")
IDS = ("a", "b", "c", "d", "e")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def materialise_s1(cache: Path = S1_CACHE, commit: str = S1_COMMIT, want_sha: str = S1_LUT_SHA,
                   repo: Path = ROOT) -> Path:
    """Write the S1 lut.npz and model_card.json of `commit` into `cache`; lut sha256 must equal want_sha."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("lut.npz", "model_card.json"):
        blob = subprocess.run(["git", "show", f"{commit}:src/sprayod/models/{name}"], cwd=repo,
                              check=True, capture_output=True).stdout
        (cache / name).write_bytes(blob)
    got = _sha(cache / "lut.npz")
    if got != want_sha:
        raise SystemExit(f"S1 lut.npz sha256 {got} != expected {want_sha}")
    return cache


class PhysicsOnly(Corrector):
    """Corrector whose residual is zero: curve = a1.assemble_curve(axis, 0, R) on the model's tau axis."""

    def _curve(self, cond):
        axis, _ = self.lut.curve(cond)
        return axis, a1.assemble_curve(axis, np.zeros_like(axis), self._ratio(cond))


def build_methods(s1_cache: Path = S1_CACHE, post_al: Path = POST_AL_MODEL, v1: Path = V1_MODEL) -> dict:
    if _sha(Path(post_al) / "lut.npz") != POST_AL_LUT_SHA:
        raise SystemExit(f"post-AL lut.npz sha256 is not {POST_AL_LUT_SHA}")
    s1 = materialise_s1(s1_cache)
    shipped = Corrector()
    if shipped.engine != "a2_mlp":
        raise SystemExit(f"shipped engine is {shipped.engine!r}, expected a2_mlp")
    return {"a": shipped, "b": Corrector(model_dir=post_al), "c": Corrector(model_dir=s1),
            "d": Corrector(model_dir=v1), "e": PhysicsOnly(model_dir=s1)}


def _rmse_bins(err: np.ndarray, x: np.ndarray, edges: list[float]) -> dict:
    b = bin_index(x, edges)
    out = {}
    for i in range(len(edges) - 1):
        e = err[b == i]
        out[f"{edges[i]:g}-{edges[i + 1]:g}"] = ({"n": 0, "rmse": None} if e.size == 0 else
                                                  {"n": int(e.size), "rmse": float(np.sqrt(np.mean(e**2))),
                                                   "bias": float(np.mean(e))})
    return out


def method_metrics(rows: dict, pred: np.ndarray, oos: np.ndarray, criteria: dict) -> dict:
    out = _metrics(rows, pred, criteria)
    err = pred - rows["true"]
    out["by_true_bin"] = _rmse_bins(err, rows["true"], TRUE_BINS)
    hi = rows["true"] >= 1.0
    out["relative_rmse_true_ge_1"] = (float(np.sqrt(np.mean((err[hi] / rows["true"][hi]) ** 2)))
                                      if hi.any() else None)
    out["per_condition"] = {str(c): {"n": int((rows["cond"] == c).sum()),
                                     "rmse": float(np.sqrt(np.mean(err[rows["cond"] == c] ** 2))),
                                     "bias": float(np.mean(err[rows["cond"] == c]))}
                            for c in sorted(set(rows["cond"]))}
    out["out_of_support_points"] = int(oos.sum())
    return out


def bootstrap_diff(err_a: np.ndarray, err_o: np.ndarray, cond: np.ndarray, n: int = 2000,
                   seed: int = 20261120) -> dict:
    """Paired condition bootstrap of RMSE(a) - RMSE(other): the same resampled conditions for both."""
    names = sorted(set(cond))
    sa = np.array([np.sum(err_a[cond == c] ** 2) for c in names])
    so = np.array([np.sum(err_o[cond == c] ** 2) for c in names])
    cnt = np.array([np.sum(cond == c) for c in names], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n, len(names)))
    d = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(so[idx].sum(1) / cnt[idx].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"n": n, "seed": seed, "conditions": len(names), "mean": float(d.mean()), "ci95": [float(lo), float(hi)]}


def sota_verdict(rmse: dict, errs: dict, cond: np.ndarray, n: int = 2000, seed: int = 20261120) -> dict:
    """rmse/errs keyed by method id. SOTA = a lowest overall RMSE and bootstrap CI upper bound < 0 vs best other."""
    best = min((k for k in rmse if k != "a"), key=lambda k: rmse[k])
    boot = bootstrap_diff(errs["a"], errs[best], cond, n, seed)
    lowest = all(rmse["a"] < rmse[k] for k in rmse if k != "a")
    sota = bool(lowest and boot["ci95"][1] < 0)
    return {"verdict": "SOTA" if sota else "not SOTA", "a_lowest_rmse": bool(lowest), "best_other": best,
            "rmse_a": rmse["a"], "rmse_best_other": rmse[best],
            "diff": rmse["a"] - rmse[best], "bootstrap": boot}


def evaluate_key(runs: list[dict], key: str, methods: dict, criteria: dict, boot_n: int = 2000) -> dict:
    rows = _rows(runs, key)
    res, errs = {}, {}
    for k in IDS:
        pred, oos = _predict(methods[k], runs, key)
        res[k] = method_metrics(rows, pred, oos, criteria)
        errs[k] = pred - rows["true"]
    res["no_correction"] = method_metrics(rows, rows["meas"], np.zeros(rows["meas"].size, bool), criteria)
    sota = sota_verdict({k: res[k]["overall"]["rmse"] for k in IDS}, errs, rows["cond"], boot_n)
    t = res["a"]["trusted_tau_meas_max"]
    return {"key": key, "methods": res, "sota": sota, "a_trusted_tau_meas_max": t,
            "a_card_trusted_tau_meas_max": card_trusted(t, criteria["tau_meas_bins"])}


def check_runs(runs: list[dict], partial: bool) -> None:
    if not runs:
        raise SystemExit("no runs recorded")
    if any(r.get("set") != "V2d" for r in runs):
        raise SystemExit("runs file holds non-V2d runs")
    if len(runs) < N_FULL and not partial:
        raise SystemExit(f"only {len(runs)} of {N_FULL} V2d runs recorded; refusing to score "
                         f"(use --partial for a labelled partial result)")
    bad = [r.get("name") for r in runs if not str(r.get("name", "")).startswith("VAL2D_")]
    if bad:
        raise SystemExit(f"run names must start with VAL2D_ (got {bad[:3]})")
    for key in KEYS:
        if any(key not in r for r in runs):
            raise SystemExit(f"every run needs {key}")
    validate_runs(runs)


def evaluate(runs_path: Path = RUNS, partial: bool = False, criteria_path: Path = CRITERIA,
             methods: dict | None = None, boot_n: int = 2000) -> dict:
    runs_path = Path(runs_path)
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    check_runs(runs, partial)
    criteria = json.loads(Path(criteria_path).read_text(encoding="utf-8"))
    methods = methods if methods is not None else build_methods()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    return {
        "set": "V2d", "partial": len(runs) < N_FULL, "runs": len(runs), "points": 8 * len(runs),
        "conditions": len({r["cond"] for r in runs}),
        "protocol_sha256": _sha(PROTOCOL), "methods_ref": {m["id"]: m["name"] for m in protocol["methods"]},
        "model_sha256": {k: methods[k].model_sha256 for k in IDS},
        "physics_only": "S1 card and tau axis, Corrector path with zero residual: a1.assemble_curve(axis, 0, R)",
        "primary": evaluate_key(runs, "measured_od_roi1mm", methods, criteria, boot_n),
        "secondary_60pct": evaluate_key(runs, "measured_od", methods, criteria, boot_n),
    }


def _print(out: dict) -> None:
    tag = " (PARTIAL)" if out["partial"] else ""
    print(f"V2d{tag}: {out['runs']} runs, {out['points']} points, {out['conditions']} conditions")
    for name in ("primary", "secondary_60pct"):
        r = out[name]
        print(f"--- {name} ({r['key']})")
        for k in IDS + ("no_correction",):
            m = r["methods"][k]
            print(f"  {k}: RMSE {m['overall']['rmse']:.4f}  MAE {m['overall']['mae']:.4f}  "
                  f"bias {m['overall']['bias']:+.4f}  oos {m['out_of_support_points']}")
        s = r["sota"]
        lo, hi = s["bootstrap"]["ci95"]
        print(f"  RMSE(a) {s['rmse_a']:.4f} vs best other ({s['best_other']}) {s['rmse_best_other']:.4f}: "
              f"diff {s['diff']:+.4f}, bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]")
        print('  (best other is fixed at the point-estimate argmin, not chosen per resample)')
        print(f"  VERDICT: {s['verdict']}")
        print(f"  trusted_tau_meas_max of (a), report only: {r['a_trusted_tau_meas_max']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.v2d.evaluate")
    ap.add_argument("--partial", action="store_true", help="score fewer than 48 runs (labelled partial)")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=None,
                    help=f"default {OUT.name}, or {OUT_PARTIAL.name} with --partial")
    ap.add_argument("--force-rerun", action="store_true", help="overwrite an existing full result (not allowed by protocol)")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = OUT_PARTIAL if a.partial else OUT
    if a.out.exists() and not a.force_rerun:
        try:
            full = not json.loads(a.out.read_text(encoding="utf-8")).get("partial", True)
        except (ValueError, OSError):
            full = False
        if full:
            raise SystemExit(f"{a.out} already holds a full V2d result; protocol says each method is scored once "
                             f"(use --force-rerun to overwrite)")
    if a.force_rerun:
        print("WARNING: --force-rerun: the V2d protocol allows ONE full scoring; this rerun must be disclosed.")
    out = evaluate(a.runs, a.partial)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    _print(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
