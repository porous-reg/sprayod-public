"""SPIKE (throwaway): blend MLP_a and ET by measured tau (ET at low tau, MLP at high tau).

    python -m training.experiments.tau_blend_spike --part cv [--seeds 1 2 3]
    python -m training.experiments.tau_blend_spike --part lao
    python -m training.experiments.tau_blend_spike --part report

Pre-registered (ledger 2026-11-20-a2-mlp-ship/progress.md, 2026-11-23) before any run:
  T1: w = sig((ln max(tau_meas, 0.01) - ln t0) / s), pred = w * MLP_a + (1 - w) * ET
  T2: w = lo + (hi - lo) * sig(...), hi >= lo   (nests a constant blend and T1)
  B0: constant w (reference, same as weakfix_spike)
Parameters are chosen ONLY on inner 3-fold OOF predictions of the outer training part (same seeds as
weakfix_spike). Outer MLP_a / ET predictions are reused from weakfix_spike_oof.npz (same splits and seeds).
Decision rule: B0 stays the hold-out candidate unless T1 or T2 beats B0 off-grid on every seed AND its CSV mean
is not worse than B0 by more than 0.002. V2c / V2d / G data are never read.
Writes training/results/experiments/tau_blend_spike.json + tau_blend_spike_oof.npz.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from training.experiments import smooth_spike as S
from training.experiments import spike_d as D
from training.experiments import weakfix_spike as W

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "tau_blend_spike.json"
OOF = ROOT / "training" / "results" / "experiments" / "tau_blend_spike_oof.npz"
T0 = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SW = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
LO = (0.0, 0.25, 0.5)
HI = (0.5, 0.75, 1.0)
NAMES = ("ET_direct", "MLP_a", "B0", "T1", "T2")
TT_BINS = ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8))


def w_tau(tm, p):
    g = W.sig((np.log(np.maximum(tm, 0.01)) - np.log(p["t0"])) / p["s"])
    return p["lo"] + (p["hi"] - p["lo"]) * g


def fit_t(tm, pm, pe, y, ow, los, his):
    best = None
    for lo, hi, t0, s in itertools.product(los, his, T0, SW):
        if hi < lo:
            continue
        p = {"lo": lo, "hi": hi, "t0": t0, "s": s}
        L = float(np.sum(ow * (W.blend(w_tau(tm, p), pm, pe) - y) ** 2))
        if best is None or L < best[0]:
            best = (L, p)
    return {**best[1], "loss": best[0]}


def inner_oof(frame, ratios, X, R, tr, inner_seed, device):
    import torch

    ftr = frame.iloc[tr].reset_index(drop=True)
    Xi, Ri = X[tr], R[tr]
    pm, pe = np.empty(len(tr)), np.empty(len(tr))
    for k, (itr, iva) in enumerate(S.cv_splits(ftr, W.INNER_FOLDS, inner_seed), start=1):
        fi = ftr.iloc[itr].reset_index(drop=True)
        p, _ = W.FIT["MLP_a"](fi, ratios, inner_seed + k, device)
        pm[iva] = p(Xi[iva], Ri[iva])
        p, _ = W.FIT["ET_direct"](fi, ratios, inner_seed + k, device)
        pe[iva] = p(Xi[iva], Ri[iva])
        torch.cuda.empty_cache()
    return pm, pe


def choose(X, y, source, tr, pm, pe):
    yi, si, tm = y[tr], source[tr], X[tr, 3]
    ow = W.objective_weights(si)
    return {"B0": W.fit_b0(pm, pe, yi, ow),
            "T1": fit_t(tm, pm, pe, yi, ow, (0.0,), (1.0,)),
            "T2": fit_t(tm, pm, pe, yi, ow, LO, HI)}


def weights(par, tm):
    return {"B0": np.full(len(tm), par["B0"]["w0"]), "T1": w_tau(tm, par["T1"]), "T2": w_tau(tm, par["T2"])}


def metrics(y, X, source, p):
    out = W.cv_metrics(y, X, source, p)
    off = source != "csv"
    e = p - y
    for a, b in TT_BINS:  # off-grid rows by tau_true, and CSV rows by tau_meas <= 1 (trusted range)
        k = off & (y >= a) & (y < b)
        out[f"off_tt_{a}-{b}"] = D.rmse(e[k]) if k.any() else None
    k = (~off) & (X[:, 3] <= 1.0)
    out["csv_tm_le1"] = D.rmse(e[k])
    return out


def run_cv(seeds, device, doc, store, prev):
    frame, source, ratios, rmap, X, R, y = D.setup()
    cv = doc.setdefault("cv", {"per_seed": {}, "params": {}})
    for seed in seeds:
        if str(seed) in cv["per_seed"]:
            continue
        t0 = time.perf_counter()
        P = {n: prev[f"cv|{seed}|{n}"].astype(float) for n in ("ET_direct", "MLP_a")}
        for n in ("B0", "T1", "T2", "w_T1", "w_T2"):
            P[n] = np.empty(len(frame))
        pars = []
        for k, (tr, te) in enumerate(S.cv_splits(frame, 5, seed), start=1):
            W.ram_guard()
            pm, pe = inner_oof(frame, ratios, X, R, tr, 100 * seed + 10 * k, device)
            store[f"inner|{seed}|{k}|MLP_a"], store[f"inner|{seed}|{k}|ET_direct"] = pm.astype(np.float32), pe.astype(np.float32)
            par = choose(X, y, source, tr, pm, pe)
            wt = weights(par, X[te, 3])
            for b in ("B0", "T1", "T2"):
                P[b][te] = wt[b] * P["MLP_a"][te] + (1 - wt[b]) * P["ET_direct"][te]
            P["w_T1"][te], P["w_T2"][te] = wt["T1"], wt["T2"]
            w_old = doc.get("_b0_ref", {}).get(f"{seed}|{k}")
            pars.append({**par, "B0_w_weakfix": w_old})
            W.log(f"cv seed {seed} fold {k}: B0 {par['B0']['w0']} (weakfix {w_old}) T1 {par['T1']} T2 {par['T2']} "
                  f"({time.perf_counter() - t0:.0f} s)")
        for n, v in P.items():
            store[f"cv|{seed}|{n}"] = v.astype(np.float32)
        cv["params"][str(seed)] = pars
        cv["per_seed"][str(seed)] = {n: metrics(y, X, source, np.clip(P[n], *S.OD_RANGE)) for n in NAMES}
        W.log(f"seed {seed}: " + " | ".join(f"{n} csv {cv['per_seed'][str(seed)][n]['csv']:.4f} off "
                                           f"{cv['per_seed'][str(seed)][n]['offgrid']:.4f}" for n in NAMES))
        save(doc, store)


def run_lao(device, doc, store, prev, seed=1):
    frame, source, ratios, rmap, X, R, y = D.setup()
    ha, csv = X[:, 0], source == "csv"
    L = doc.setdefault("lao", {"levels": {}})
    for lev in W.LAO_LEVELS:
        if f"{lev:g}" in L["levels"]:
            continue
        W.ram_guard()
        t0 = time.perf_counter()
        te = np.flatnonzero(csv & np.isclose(ha, lev))
        tr = np.flatnonzero(~(csv & np.isclose(ha, lev)) & ~((~csv) & (np.abs(ha - lev) < 2.5)))
        assert np.array_equal(te, prev[f"lao|{lev:g}|idx"])
        pm, pe = inner_oof(frame, ratios, X, R, tr, 1000 + int(lev), device)
        par = choose(X, y, source, tr, pm, pe)
        wt = weights(par, X[te, 3])
        pred = {n: prev[f"lao|{lev:g}|{n}"].astype(float) for n in ("ET_direct", "MLP_a")}
        for b in ("B0", "T1", "T2"):
            pred[b] = wt[b] * pred["MLP_a"] + (1 - wt[b]) * pred["ET_direct"]
        _, inv = D.cond_ids(X[te])
        ent = {"params": par, "models": {}}
        for n in NAMES:
            p = np.clip(pred[n], *S.OD_RANGE)
            ent["models"][n] = {"rmse_cond_equal": D.cond_equal(y[te], p, inv)[0], "rmse": D.rmse(p - y[te])}
        L["levels"][f"{lev:g}"] = ent
        W.log(f"LAO {lev:g}: " + " ".join(f"{n} {ent['models'][n]['rmse_cond_equal']:.3f}" for n in NAMES)
              + f" T2 {par['T2']} ({time.perf_counter() - t0:.0f} s)")
        save(doc, store)


def report(doc):
    if "cv" in doc and doc["cv"]["per_seed"]:
        ps = doc["cv"]["per_seed"]
        seeds = sorted(ps)
        doc["cv"]["mean"] = {n: {k: (float(np.mean([ps[s][n][k] for s in seeds])) if ps[seeds[0]][n][k] is not None else None)
                                 for k in ps[seeds[0]][n]} for n in NAMES}
        b0 = [ps[s]["B0"]["offgrid"] for s in seeds]
        dec = {"seeds": seeds, "B0_off": b0}
        ok = []
        for t in ("T1", "T2"):
            tt = [ps[s][t]["offgrid"] for s in seeds]
            every = all(a < b for a, b in zip(tt, b0))
            csv_ok = doc["cv"]["mean"][t]["csv"] - doc["cv"]["mean"]["B0"]["csv"] <= 0.002
            dec[t] = {"off": tt, "beats_B0_every_seed": every, "csv_ok": csv_ok}
            if every and csv_ok:
                ok.append((doc["cv"]["mean"][t]["offgrid"], t))
        dec["candidate"] = min(ok)[1] if ok and len(seeds) == 3 else ("B0" if len(seeds) == 3 else "incomplete")
        doc["decision"] = dec
        W.log("CV mean: " + " | ".join(f"{n} csv {doc['cv']['mean'][n]['csv']:.4f} off {doc['cv']['mean'][n]['offgrid']:.4f}"
                                       for n in NAMES))
        W.log(f"decision: {dec}")
    if "lao" in doc and len(doc["lao"]["levels"]) == len(W.LAO_LEVELS):
        doc["lao"]["mean"] = {n: float(np.mean([doc["lao"]["levels"][f"{lv:g}"]["models"][n]["rmse_cond_equal"]
                                                for lv in W.LAO_LEVELS])) for n in NAMES}
        W.log("LAO mean: " + " ".join(f"{n} {v:.3f}" for n, v in doc["lao"]["mean"].items()))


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
    prev = dict(np.load(W.OOF))
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    store = dict(np.load(OOF)) if OOF.exists() else {}
    wk = json.loads(W.OUT.read_text(encoding="utf-8"))
    doc["_b0_ref"] = {f"{s}|{k + 1}": inf["inner"]["B0"]["w0"] for s, infos in wk["cv"]["info"].items()
                      for k, inf in enumerate(infos)}
    doc.setdefault("settings", {"T0": T0, "S": SW, "LO": LO, "HI": HI, "device": device,
                                "outer_predictions": "reused from weakfix_spike_oof.npz"})
    if a.part == "cv":
        run_cv(a.seeds, device, doc, store, prev)
    elif a.part == "lao":
        run_lao(device, doc, store, prev)
    report(doc)
    save(doc, store)


if __name__ == "__main__":
    main()
