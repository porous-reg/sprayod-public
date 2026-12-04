"""SPIKE (throwaway): fix MLP_a weak spots (HA -> 0, N_eq >= 7 & small d, N_eq <= 1.5) without hold-out data.

    python -m training.experiments.weakfix_spike --part cv [--seeds 1 2 3]
    python -m training.experiments.weakfix_spike --part lao
    python -m training.experiments.weakfix_spike --part report      (recompute metrics from the saved OOF file)

Candidates (all pre-registered here, before any numbers were seen):
  ET_direct, MLP_a        baselines (smooth_spike fitters, shipped MLP recipe = MLP_a)
  B0                      r = w0 * MLP + (1 - w0) * ET, one constant w0 (reference for B1)
  B1                      w = w0 (1 - a g_a)(1 - b g_c)(1 - c g_f), fixed smooth bumps:
                            g_a = exp(-HA / 5),  g_c = sig((N - 7) / 0.3) sig((ln 3.4 - ln d) / 0.15),
                            g_f = sig((1.5 - N) / 0.2); grid w0 in 0.5..1 (0.1), a, b, c in 0..1 (0.25)
  B2                      w = sig(theta . phi(HA, N, ln d)), phi = quadratic + exp(-HA/5), L2 1e-3, L-BFGS
  M2w                     MLP_a with weight 3 on rows with HA <= 5 or (N >= 7 & d <= 3.4) or N <= 1.5
  M2f                     MLP_a with 2 extra inputs: 1 / N^2 and (HA / 30)^2
B0/B1/B2 parameters are chosen ONLY on inner out-of-fold predictions: inner grouped 3-fold CV
(refit.cv_splits) of MLP_a and ET on the outer training part. Objective = 0.5 MSE(csv rows) +
0.5 MSE(off-grid rows) of the clipped blend. The outer MLP_a / ET fits are then blended with that w.
Data: refit.merged(include_selection=True) (CSV + V2 + V2b + AL). V2c / V2d / G data are never read.
Writes training/results/experiments/weakfix_spike.json + weakfix_spike_oof.npz.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from training.experiments import smooth_spike as S
from training.experiments import spike_d as D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "weakfix_spike.json"
OOF = ROOT / "training" / "results" / "experiments" / "weakfix_spike_oof.npz"
INNER_FOLDS = 3
M2W_WEIGHT = 3.0
BASE = ("ET_direct", "MLP_a", "M2w", "M2f")
BLENDS = ("B0", "B1", "B2")
ALL = BASE + BLENDS
LAO_LEVELS = D.LAO_LEVELS


def log(m):
    print(m, flush=True)


def ram_guard(min_gb=12.0, max_wait_s=1800):
    """Wait (up to 30 min) until at least min_gb RAM is available (shared machine)."""
    import psutil

    t0 = time.time()
    while (avail := psutil.virtual_memory().available / 2 ** 30) < min_gb and time.time() - t0 < max_wait_s:
        log(f"ram_guard: {avail:.1f} GB available < {min_gb} GB, waiting")
        time.sleep(30)


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ subsets
def subsets(X):
    a, n, d = X[:, 0], X[:, 1], X[:, 2]
    return {"ha_le5": a <= 5.0, "corner_N7_d3.4": (n >= 7.0) & (d <= 3.4), "N_le1.5": n <= 1.5}


def boundary(X):
    s = subsets(X)
    return s["ha_le5"] | s["corner_N7_d3.4"] | s["N_le1.5"]


# ------------------------------------------------------------------ fitters
def m2w_fitter(frame, ratios, seed, device, source=None):
    X, y, Z, naive = S._arrays(frame, ratios, S.SPECS["C_add"])
    R = Z[:, 4]
    w = np.where(boundary(X), M2W_WEIGHT, 1.0)
    pr, ep = S.fit_mlp(frame, S.mlp_inputs(X, R), y - naive, w, S.MLP_VARIANTS["MLP_a"], seed, device)
    return (lambda Xq, Rq: Xq[:, 3] / Rq + pr(S.mlp_inputs(Xq, Rq))), {"best_epochs": ep}


def f_inputs(X, R):
    return np.column_stack([S.mlp_inputs(X, R), 1.0 / X[:, 1] ** 2, (X[:, 0] / 30.0) ** 2]).astype(np.float32)


def m2f_fitter(frame, ratios, seed, device, source=None):
    X, y, Z, naive = S._arrays(frame, ratios, S.SPECS["C_add"])
    R = Z[:, 4]
    pr, ep = S.fit_mlp(frame, f_inputs(X, R), y - naive, np.ones(len(y)), S.MLP_VARIANTS["MLP_a"], seed, device)
    return (lambda Xq, Rq: Xq[:, 3] / Rq + pr(f_inputs(Xq, Rq))), {"best_epochs": ep}


FIT = {"ET_direct": lambda f, r, s, dv: S.fitter_et(f, r, s, dv),
       "MLP_a": lambda f, r, s, dv: S.make_fitter_mlp(S.MLP_VARIANTS["MLP_a"])(f, r, s, dv),
       "M2w": lambda f, r, s, dv: m2w_fitter(f, r, s, dv),
       "M2f": lambda f, r, s, dv: m2f_fitter(f, r, s, dv)}


# ------------------------------------------------------------------ blend weights
def bumps(X):
    a, n, ld = X[:, 0], X[:, 1], np.log(X[:, 2])
    g_a = np.exp(-a / 5.0)
    g_c = sig((n - 7.0) / 0.3) * sig((np.log(3.4) - ld) / 0.15)
    g_f = sig((1.5 - n) / 0.2)
    return g_a, g_c, g_f


def w_b1(X, p):
    g_a, g_c, g_f = bumps(X)
    return p["w0"] * (1 - p["a"] * g_a) * (1 - p["b"] * g_c) * (1 - p["c"] * g_f)


def phi(X):
    a = X[:, 0] / 30.0
    n = (X[:, 1] - 1.0) / 7.0
    l = (np.log(X[:, 2]) - S.LD0) / (S.LD1 - S.LD0)
    return np.column_stack([np.ones(len(X)), a, n, l, a * a, n * n, l * l, a * n, a * l, n * l, np.exp(-X[:, 0] / 5.0)])


def w_b2(X, theta):
    return sig(phi(X) @ np.asarray(theta))


def objective_weights(source):
    off = source != "csv"
    return np.where(off, 0.5 / max(off.sum(), 1), 0.5 / max((~off).sum(), 1))


def blend(w, pm, pe):
    return np.clip(w * pm + (1 - w) * pe, *S.OD_RANGE)


def fit_b0(pm, pe, y, ow):
    best = None
    for w0 in np.round(np.arange(0.0, 1.0001, 0.05), 2):
        L = float(np.sum(ow * (blend(w0, pm, pe) - y) ** 2))
        if best is None or L < best[0]:
            best = (L, float(w0))
    return {"w0": best[1], "loss": best[0]}


def fit_b1(X, pm, pe, y, ow):
    best = None
    for w0, a, b, c in itertools.product(np.round(np.arange(0.5, 1.0001, 0.1), 2), *([np.arange(0, 1.0001, 0.25)] * 3)):
        p = {"w0": float(w0), "a": float(a), "b": float(b), "c": float(c)}
        L = float(np.sum(ow * (blend(w_b1(X, p), pm, pe) - y) ** 2))
        if best is None or L < best[0]:
            best = (L, p)
    return {**best[1], "loss": best[0]}


def fit_b2(X, pm, pe, y, ow, lam=1e-3):
    P = phi(X)

    def f(th):
        w = sig(P @ th)
        b = w * pm + (1 - w) * pe
        inr = (b > S.OD_RANGE[0]) & (b < S.OD_RANGE[1])
        r = np.clip(b, *S.OD_RANGE) - y
        L = np.sum(ow * r * r) + lam * np.sum(th[1:] ** 2)
        g = P.T @ (2 * ow * r * inr * (pm - pe) * w * (1 - w))
        g[1:] += 2 * lam * th[1:]
        return L, g

    res = minimize(f, np.zeros(P.shape[1]), jac=True, method="L-BFGS-B")
    return {"theta": res.x.tolist(), "loss": float(res.fun), "converged": bool(res.success)}


# ------------------------------------------------------------------ one outer split
def outer_split(frame, source, ratios, X, R, y, tr, te, seed, device, inner_seed):
    """Fit all base models on tr, choose blend weights on inner OOF of tr; return raw predictions on te."""
    import torch

    ftr = frame.iloc[tr].reset_index(drop=True)
    pred, info = {}, {}
    for name in BASE:
        p, inf = FIT[name](ftr, ratios, seed, device)
        pred[name] = p(X[te], R[te])
        info[name] = {k: v for k, v in inf.items() if not k.startswith("_")}
        torch.cuda.empty_cache()
    # inner OOF of MLP_a and ET on the outer training part
    Xi, Ri, yi, si = X[tr], R[tr], y[tr], source[tr]
    pm, pe = np.empty(len(tr)), np.empty(len(tr))
    for k, (itr, iva) in enumerate(S.cv_splits(ftr, INNER_FOLDS, inner_seed), start=1):
        fi = ftr.iloc[itr].reset_index(drop=True)
        p, _ = FIT["MLP_a"](fi, ratios, inner_seed + k, device)
        pm[iva] = p(Xi[iva], Ri[iva])
        p, _ = FIT["ET_direct"](fi, ratios, inner_seed + k, device)
        pe[iva] = p(Xi[iva], Ri[iva])
        torch.cuda.empty_cache()
    ow = objective_weights(si)
    b0, b1, b2 = fit_b0(pm, pe, yi, ow), fit_b1(Xi, pm, pe, yi, ow), fit_b2(Xi, pm, pe, yi, ow)
    info["inner"] = {"B0": b0, "B1": b1, "B2": b2,
                     "inner_rmse_csv": {"MLP_a": D.rmse(np.clip(pm, *S.OD_RANGE)[si == "csv"] - yi[si == "csv"]),
                                        "ET_direct": D.rmse(np.clip(pe, *S.OD_RANGE)[si == "csv"] - yi[si == "csv"])},
                     "inner_rmse_off": {"MLP_a": D.rmse(np.clip(pm, *S.OD_RANGE)[si != "csv"] - yi[si != "csv"]),
                                        "ET_direct": D.rmse(np.clip(pe, *S.OD_RANGE)[si != "csv"] - yi[si != "csv"])}}
    wt = {"B0": np.full(len(te), b0["w0"]), "B1": w_b1(X[te], b1), "B2": w_b2(X[te], b2["theta"])}
    for b in BLENDS:
        pred[b] = wt[b] * pred["MLP_a"] + (1 - wt[b]) * pred["ET_direct"]
        pred[f"w_{b}"] = wt[b]
    return pred, info


# ------------------------------------------------------------------ metrics
def cv_metrics(y, X, source, p):
    out = D.metrics(y, X[:, 3], source, p)
    e = p - y
    csv = source == "csv"
    for nm, k in subsets(X).items():
        out[f"sub_{nm}"] = D.rmse(e[k])
        out[f"sub_{nm}_csv"] = D.rmse(e[k & csv])
        out[f"sub_{nm}_off"] = D.rmse(e[k & ~csv])
        out[f"sub_{nm}_bias"] = float(np.mean(e[k]))
    return out


def w_summary(X, w):
    return {"mean": float(w.mean()), **{nm: float(w[k].mean()) if k.any() else None for nm, k in subsets(X).items()}}


# ------------------------------------------------------------------ parts
def run_cv(seeds, device, doc, store):
    frame, source, ratios, rmap, X, R, y = D.setup()
    doc["cv"] = doc.get("cv", {"per_seed": {}, "info": {}})
    for seed in seeds:
        if str(seed) in doc["cv"]["per_seed"]:
            continue  # resume
        t0 = time.perf_counter()
        P = {n: np.empty(len(frame)) for n in ALL + tuple(f"w_{b}" for b in BLENDS)}
        infos = []
        for k, (tr, te) in enumerate(S.cv_splits(frame, 5, seed), start=1):
            ram_guard()
            pred, info = outer_split(frame, source, ratios, X, R, y, tr, te, seed + k, device, 100 * seed + 10 * k)
            for n, v in pred.items():
                P[n][te] = v
            infos.append(info)
            log(f"cv seed {seed} fold {k}: B1 {info['inner']['B1']} B0 {info['inner']['B0']['w0']} "
                f"({time.perf_counter() - t0:.0f} s)")
        for n, v in P.items():
            store[f"cv|{seed}|{n}"] = v.astype(np.float32)
        doc["cv"]["info"][str(seed)] = infos
        doc["cv"]["per_seed"][str(seed)] = {n: cv_metrics(y, X, source, np.clip(P[n], *S.OD_RANGE)) for n in ALL}
        doc["cv"]["per_seed"][str(seed)]["weights"] = {b: w_summary(X, P[f"w_{b}"]) for b in BLENDS}
        log(f"seed {seed}: " + " | ".join(f"{n} csv {doc['cv']['per_seed'][str(seed)][n]['csv']:.4f} off "
                                         f"{doc['cv']['per_seed'][str(seed)][n]['offgrid']:.4f}" for n in ALL))
        save(doc, store)


def run_lao(device, doc, store, seed=1):
    frame, source, ratios, rmap, X, R, y = D.setup()
    ha = X[:, 0]
    csv = source == "csv"
    out = doc.get("lao") or {"settings": {"seed": seed, "exclude_offgrid_within_deg": 2.5, "inner_folds": INNER_FOLDS},
                             "levels": {}}
    for lev in LAO_LEVELS:
        if f"{lev:g}" in out["levels"] and f"lao|{lev:g}|idx" in store:
            continue  # resume
        ram_guard()
        t0 = time.perf_counter()
        te = np.flatnonzero(csv & np.isclose(ha, lev))
        tr = np.flatnonzero(~(csv & np.isclose(ha, lev)) & ~((~csv) & (np.abs(ha - lev) < 2.5)))
        pred, info = outer_split(frame, source, ratios, X, R, y, tr, te, seed, device, 1000 + int(lev))
        _, inv = D.cond_ids(X[te])
        ent = {"n_test_rows": len(te), "info": info, "models": {}}
        for n in ALL:
            p = np.clip(pred[n], *S.OD_RANGE)
            ce, _ = D.cond_equal(y[te], p, inv)
            ent["models"][n] = {"rmse_cond_equal": ce, "rmse": D.rmse(p - y[te]), "mean_signed": float(np.mean(p - y[te]))}
            store[f"lao|{lev:g}|{n}"] = pred[n].astype(np.float32)
        for b in BLENDS:
            store[f"lao|{lev:g}|w_{b}"] = pred[f"w_{b}"].astype(np.float32)
        store[f"lao|{lev:g}|idx"] = te
        out["levels"][f"{lev:g}"] = ent
        log(f"LAO {lev:g}: " + " ".join(f"{n} {ent['models'][n]['rmse_cond_equal']:.3f}" for n in ALL)
            + f" B1 {info['inner']['B1']} ({time.perf_counter() - t0:.0f} s)")
        doc["lao"] = out
        save(doc, store)


def report(doc, store):
    """Aggregate: CV mean/sd over seeds, LAO mean + pooled weak-spot subsets on LAO test rows."""
    frame, source, ratios, rmap, X, R, y = D.setup()
    if "cv" in doc:
        seeds = sorted(doc["cv"]["per_seed"])
        doc["cv"]["mean"], doc["cv"]["sd"] = {}, {}
        for n in ALL:
            keys = doc["cv"]["per_seed"][seeds[0]][n].keys()
            doc["cv"]["mean"][n] = {k: float(np.mean([doc["cv"]["per_seed"][s][n][k] for s in seeds])) for k in keys}
            doc["cv"]["sd"][n] = {k: float(np.std([doc["cv"]["per_seed"][s][n][k] for s in seeds], ddof=1))
                                  if len(seeds) > 1 else None for k in keys}
    if "lao" in doc and len(doc["lao"]["levels"]) == len(LAO_LEVELS):
        L = doc["lao"]
        L["mean"] = {n: float(np.mean([L["levels"][f"{lv:g}"]["models"][n]["rmse_cond_equal"] for lv in LAO_LEVELS]))
                     for n in ALL}
        idx = np.concatenate([store[f"lao|{lv:g}|idx"] for lv in LAO_LEVELS])
        Xl, yl = X[idx], y[idx]
        L["pooled_subsets"] = {}
        for n in ALL:
            p = np.clip(np.concatenate([store[f"lao|{lv:g}|{n}"] for lv in LAO_LEVELS]).astype(float), *S.OD_RANGE)
            L["pooled_subsets"][n] = {nm: D.rmse(p[k] - yl[k]) for nm, k in subsets(Xl).items()}
        L["pooled_subsets"]["n_rows"] = {nm: int(k.sum()) for nm, k in subsets(Xl).items()}
        L["weights"] = {b: {f"{lv:g}": float(np.mean(store[f"lao|{lv:g}|w_{b}"])) for lv in LAO_LEVELS} for b in BLENDS}
    save(doc, store)
    if "cv" in doc:
        log("CV mean: " + " | ".join(f"{n} csv {doc['cv']['mean'][n]['csv']:.4f} off {doc['cv']['mean'][n]['offgrid']:.4f}"
                                     for n in ALL))
    if "lao" in doc and "mean" in doc["lao"]:
        log("LAO mean: " + " ".join(f"{n} {v:.3f}" for n, v in doc["lao"]["mean"].items()))


def save(doc, store):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(OOF, **store)


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "lao", "report"], required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    store = dict(np.load(OOF)) if OOF.exists() else {}
    doc.setdefault("settings", {"inner_folds": INNER_FOLDS, "m2w_weight": M2W_WEIGHT, "device": device,
                                "objective": "0.5 MSE_csv + 0.5 MSE_off on inner OOF, clipped blend",
                                "b1_grid": "w0 0.5..1 step 0.1; a,b,c 0..1 step 0.25", "b2": "quadratic logistic, L2 1e-3",
                                "outer_fit_seed": "cv: split seed + k; lao: 1", "inner_seed": "cv 100 s + 10 k; lao 1000 + level"})
    if a.part == "cv":
        run_cv(a.seeds, device, doc, store)
    elif a.part == "lao":
        run_lao(device, doc, store)
    report(doc, store)


if __name__ == "__main__":
    main()
