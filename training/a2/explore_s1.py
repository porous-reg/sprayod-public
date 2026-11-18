"""S1 layout search (A2 Task 4): score candidate table axes on V2+V2b without building full tables.

    python -m training.a2.explore_s1

For each layout only the 8 corner nodes per V2/V2b condition are filled (same bracket and
multilinear weights as sprayod.lut.Lut, same assemble_curve and np.interp as the runtime), so
"L0_current" reproduces the shipped scores exactly. "direct" is ET-C at the exact condition R
(no table): the floor a table can reach. Writes training/results/a2/s1_explore.json (git-ignored).
Round 1 and round 2 layouts were run by editing LAYOUTS; results kept as s1_explore_round{1,2}.json.
"""
import json
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sprayod import a1
from sprayod.lut import _bracket
from training.data import SEED, load_dataset
from training.experiments.physics_residual import SPECS, TARGETS, _arrays, _fit_et, design, load_ratios, lookup_ratio
from training.export_a1 import N_ESTIMATORS
from training.lut import TABLE_AXES, subdivided_diameters
from training.a2 import select as sel
from training.a2.export_s1 import node_ratios_for


def dia_axis(a, b):
    return subdivided_diameters(a, b)


def axes(dk=(2, 2), ha=2.5, neq=0.25, tau=0.01):
    d = dia_axis(*dk)
    if dk == (2, 2):
        d = TABLE_AXES["diameter_um"]
    return {"half_angle_deg": np.round(np.arange(0, 30.0001, ha), 6),
            "n_eq": np.round(np.arange(1.0, 8.0001, neq), 6),
            "diameter_um": d,
            "tau_meas": np.round(np.arange(-0.2, 8.0001, tau), 4)}


LAYOUTS = {
    "L0_current": axes(),
    "d6_4_ha1.25_t02": axes((6, 4), ha=1.25, tau=0.02),
    "d6_4_ha1.25_n0.5_t02": axes((6, 4), ha=1.25, neq=0.5, tau=0.02),
    "d4_2_ha1.25_n0.5_t02": axes((4, 2), ha=1.25, neq=0.5, tau=0.02),
    "d4_4_ha1.25_n0.5_t02": axes((4, 4), ha=1.25, neq=0.5, tau=0.02),
    "d6_2_ha1.25_n0.5_t02": axes((6, 2), ha=1.25, neq=0.5, tau=0.02),
    "d6_4_ha1.0_n0.5_t02": axes((6, 4), ha=1.0, neq=0.5, tau=0.02),
    "d6_4_ha0.625_n0.5_t02": axes((6, 4), ha=0.625, neq=0.5, tau=0.02),
    "d8_4_ha0.625_n0.5_t02": axes((8, 4), ha=0.625, neq=0.5, tau=0.02),
    "d6_4_ha1.25_n0.5_t04": axes((6, 4), ha=1.25, neq=0.5, tau=0.04),
}

if __name__ == "__main__":
    sets = {"v2": sel._load(sel.RUNS_V2), "v2b": sel._load(sel.RUNS_V2B)}
    conds = sorted({(r["half_angle_deg"], r["f_stop"], r["diameter_um"]) for s in sets.values() for r in s})
    print(len(conds), "conditions")
    need = set()
    for ax in LAYOUTS.values():
        logd = np.log(ax["diameter_um"])
        for h, f, d in conds:
            i, _ = _bracket(ax["half_angle_deg"], h); j, _ = _bracket(ax["n_eq"], f); k, _ = _bracket(logd, np.log(d))
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        need.add((ax["half_angle_deg"][i + a], ax["n_eq"][j + b], ax["diameter_um"][k + c]))
    nodes = node_ratios_for(sorted(need), workers=12)
    ratios = pd.concat([nodes, load_ratios()], ignore_index=True)
    df = load_dataset()
    spec = SPECS["C_add"]
    t0 = time.perf_counter()
    X, y, Z, naive = _arrays(df, ratios, spec)
    t = TARGETS[spec.et_target].encode(y, X[:, 3], naive)
    et = _fit_et(Z, t, SEED, N_ESTIMATORS)
    print("fit", time.perf_counter() - t0)

    def resid(X):
        Zq, _ = design(X, lookup_ratio(X, ratios), spec.extras)
        return et.predict(Zq).astype(np.float32).astype(np.float64)

    cache = {}

    def node_curve(node, tau):
        k = (node, len(tau))
        if k not in cache:
            Xq = np.column_stack([np.full((len(tau), 3), node), tau])
            cache[k] = resid(Xq)
        return cache[k]

    criteria = json.loads(sel.CRITERIA.read_text(encoding="utf-8"))
    results = {}

    def score(curve_fn):
        class Fake:
            def correct(self, tau, cond):
                ax, c = curve_fn(cond)
                return SimpleNamespace(tau_true=np.interp(tau, ax, c), flags=np.zeros(np.shape(tau), np.uint8))
        out, rows_all, pred_all = {}, [], []
        for name, runs in sets.items():
            rows = sel._rows(runs, sel.KEY)
            pred, _ = sel._predict(Fake(), runs, sel.KEY)
            out[name] = sel._score(rows, pred, criteria)
            rows_all.append(rows); pred_all.append(pred)
        pooled = {k: np.concatenate([r[k] for r in rows_all]) for k in ("meas", "true", "range")}
        pooled["cond"] = np.concatenate([[f"{n}:{c}" for c in r["cond"]] for n, r in zip(sets, rows_all)])
        out["pooled"] = sel._score(pooled, np.concatenate(pred_all), criteria)
        return out

    for name, ax in LAYOUTS.items():
        tau = ax["tau_meas"]
        logd = np.log(ax["diameter_um"])

        def curve_fn(cond, ax=ax, tau=tau, logd=logd):
            i, wa = _bracket(ax["half_angle_deg"], cond.half_angle_deg)
            j, wn = _bracket(ax["n_eq"], cond.n_eq)
            k, wd = _bracket(logd, np.log(cond.diameter_um))
            out = np.zeros(tau.size)
            for a, fa in ((0, 1 - wa), (1, wa)):
                for b, fb in ((0, 1 - wn), (1, wn)):
                    for c, fc in ((0, 1 - wd), (1, wd)):
                        w = fa * fb * fc
                        if w:
                            node = (ax["half_angle_deg"][i + a], ax["n_eq"][j + b], ax["diameter_um"][k + c])
                            out += w * node_curve(node, tau)
            R = a1.condition_ratio(cond.half_angle_deg, cond.n_eq, cond.diameter_um)
            return tau, a1.assemble_curve(tau, out, R)

        results[name] = score(curve_fn)
        results[name]["shape"] = [len(ax[k]) for k in ("half_angle_deg", "n_eq", "diameter_um", "tau_meas")]
        print(name, results[name]["shape"], {k: round(results[name][k]["rmse"], 4) for k in ("v2", "v2b", "pooled")}, flush=True)

    # direct: ET at the exact condition R (no table)
    tau = TABLE_AXES["tau_meas"]
    extra = pd.DataFrame([(h, f, d, a1.condition_ratio(h, f, d)) for h, f, d in conds], columns=ratios.columns)
    ratios = pd.concat([ratios, extra], ignore_index=True)

    def direct(cond):
        Xq = np.column_stack([np.full((len(tau), 3), (cond.half_angle_deg, cond.n_eq, cond.diameter_um)), tau])
        R = a1.condition_ratio(cond.half_angle_deg, cond.n_eq, cond.diameter_um)
        return tau, a1.assemble_curve(tau, resid(Xq), R)

    results["direct"] = score(direct)
    print("direct", {k: round(results["direct"][k]["rmse"], 4) for k in ("v2", "v2b", "pooled")})
    out = sel.ROOT / "training" / "results" / "a2" / "s1_explore.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    for name, r in results.items():
        print(f"{name:<24}", " ".join(f"{b}:{st['rmse']:.4f}" for b, st in r["pooled"]["by_bin"].items()))
