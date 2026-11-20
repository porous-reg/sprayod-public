"""SPIKE (throwaway): smooth residual models vs the step-wise ET C_add residual, grouped CV only.

    python -m training.experiments.smooth_spike [--models ET_direct MLP_a ...] [--seeds 1 2 3]

Target for all: resid_naive = tau_true - tau_meas / R (C_add). Folds: training.a2.refit.cv_splits
(5 folds, grouped by condition, stratified on angle rounded to 5 deg), split seeds 1, 2, 3.
Merged frame: CSV + AL + V2 + V2b (merged(include_selection=True)). V2c / G data are never read.
Writes training/results/experiments/smooth_spike.json (merged per model, so models can run one at a time).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from training.a2.export_s1 import node_ratios_for
from training.a2.refit import BINS, cv_splits, merged, ratios_for_frame
from training.data import FEATURES, SEED, TARGET, _condition_ids
from training.experiments.physics_residual import COND, OD_GRID, OD_RANGE, SPECS, TARGETS, _arrays, _fit_et

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "smooth_spike.json"
SWEEP_CACHE = ROOT / "training" / "results" / "experiments" / "smooth_spike_ratios.csv"
LD0, LD1 = math.log(2.5), math.log(21.5)
N_D = 200
OFFGRID_W = 4.0  # MLP_c: weight of V2 / V2b / AL rows (1,920 rows x 4 vs 14,272 csv rows -> 35 % of the loss)

MLP_VARIANTS = {
    "MLP_a": {"width": 128, "depth": 3, "offgrid_weight": 1.0},
    "MLP_b": {"width": 256, "depth": 4, "offgrid_weight": 1.0},
    "MLP_c": {"width": 128, "depth": 3, "offgrid_weight": OFFGRID_W},
}
MLP_TRAIN = {"ensemble": 5, "act": "SiLU", "opt": "AdamW", "lr": 3e-3, "weight_decay": 1e-4, "batch": 1024,
             "max_epochs": 1500, "patience": 150, "schedule": "cosine to 2% over max_epochs", "loss": "(weighted) MSE",
             "inner_val": "1/7 of training-fold conditions (StratifiedGroupKFold on angle/5 deg), early stop per member"}
INPUT_DOC = "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), tau_meas/8, R, (tau_meas/R)/8; target / std"


def log(m):
    print(m, flush=True)


def mlp_inputs(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.column_stack([X[:, 0] / 30.0, (X[:, 1] - 1.0) / 7.0, (np.log(X[:, 2]) - LD0) / (LD1 - LD0),
                            X[:, 3] / 8.0, R, X[:, 3] / R / 8.0]).astype(np.float32)


# ------------------------------------------------------------------ batched MLP ensemble
class EnsMLP:
    """E independent MLPs trained in one batched forward pass (weights (E, in, out))."""

    def __init__(self, n_in, width, depth, E, seed, device):
        import torch

        g = torch.Generator().manual_seed(seed)
        dims = [n_in] + [width] * depth + [1]
        self.W, self.b = [], []
        for a, b in zip(dims[:-1], dims[1:]):
            w = (torch.rand(E, a, b, generator=g) * 2 - 1) * math.sqrt(6.0 / (a + b))  # Glorot uniform
            self.W.append(w.to(device).requires_grad_(True))
            self.b.append(torch.zeros(E, 1, b, device=device, requires_grad=True))
        self.E = E

    def params(self):
        return self.W + self.b

    def __call__(self, x):  # x (E, n, in) or (n, in)
        import torch.nn.functional as F

        h = x if x.dim() == 3 else x.unsqueeze(0).expand(self.E, -1, -1)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = F.silu(h)
        return h[..., 0]  # (E, n)


def inner_split(frame: pd.DataFrame, seed: int):
    label = np.round(frame[FEATURES[0]].to_numpy(float) / 5.0).astype(int)
    skf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    return next(iter(skf.split(frame, label, _condition_ids(frame))))


def fit_mlp(frame, Zin, t, w, cfg, seed, device):
    """Returns predict(Zin) -> residual (ensemble mean) and the best epochs."""
    import torch

    fi, vi = inner_split(frame, seed)
    mu, sd = float(np.mean(t[fi])), float(np.std(t[fi]))
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    xf, yf, wf = T(Zin[fi]), T((t[fi] - mu) / sd), T(w[fi] / w[fi].mean())
    xv, yv, wv = T(Zin[vi]), T((t[vi] - mu) / sd), T(w[vi] / w[vi].mean())
    E = MLP_TRAIN["ensemble"]
    net = EnsMLP(Zin.shape[1], cfg["width"], cfg["depth"], E, seed, device)
    opt = torch.optim.AdamW(net.params(), lr=MLP_TRAIN["lr"], weight_decay=MLP_TRAIN["weight_decay"])
    n_ep = MLP_TRAIN["max_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * e / n_ep)))
    gen = torch.Generator(device=device).manual_seed(seed)
    n, bs = len(xf), MLP_TRAIN["batch"]
    best = torch.full((E,), float("inf"), device=device)
    best_state = [p.detach().clone() for p in net.params()]
    best_ep = np.zeros(E, int)
    stale = np.zeros(E, int)
    for ep in range(1, n_ep + 1):
        order = torch.stack([torch.randperm(n, generator=gen, device=device) for _ in range(E)])  # own order per member
        for s in range(0, n, bs):
            idx = order[:, s:s + bs]
            pred = net(xf[idx])
            loss = (wf[idx] * (pred - yf[idx]) ** 2).mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            vl = (wv * (net(xv) - yv) ** 2).mean(1)
            imp = vl < best - 1e-7
            if imp.any():
                best = torch.where(imp, vl, best)
                for bp, p in zip(best_state, net.params()):
                    bp[imp] = p.detach()[imp]
            impn = imp.cpu().numpy()
            best_ep[impn] = ep
            stale = np.where(impn, 0, stale + 1)
        if (stale >= MLP_TRAIN["patience"]).all():
            break
    with torch.no_grad():
        for bp, p in zip(best_state, net.params()):
            p.copy_(bp)

    def predict(Z):
        out = []
        with torch.no_grad():
            for s in range(0, len(Z), 50_000):
                out.append(net(T(Z[s:s + 50_000])).mean(0).cpu().numpy().astype(float))
        return np.concatenate(out) * sd + mu

    return predict, best_ep.tolist()


# ------------------------------------------------------------------ model wrappers
# Each "fitter" takes (train frame, ratios, seed) and returns predict_tau(X, R) -> raw tau_true (no clip).
def fitter_et(frame, ratios, seed, device):
    spec = SPECS["C_add"]
    X, y, Z, naive = _arrays(frame, ratios, spec)
    tgt = TARGETS[spec.et_target]
    et = _fit_et(Z, tgt.encode(y, X[:, 3], naive), seed, 350)

    def predict(Xq, Rq):
        nv = Xq[:, 3] / Rq
        return nv + et.predict(np.column_stack([Xq, Rq, nv]))

    return predict, {}


def make_fitter_mlp(cfg):
    def fitter(frame, ratios, seed, device, source=None):
        X, y, Z, naive = _arrays(frame, ratios, SPECS["C_add"])
        R = Z[:, 4]
        t = y - naive
        w = np.ones(len(y))
        if source is not None and cfg["offgrid_weight"] != 1.0:
            w[np.asarray(source) != "csv"] = cfg["offgrid_weight"]
        pr, ep = fit_mlp(frame, mlp_inputs(X, R), t, w, cfg, seed, device)
        return (lambda Xq, Rq: Xq[:, 3] / Rq + pr(mlp_inputs(Xq, Rq))), {"best_epochs": ep}
    return fitter


def fitter_gp(frame, ratios, seed, device):
    from training.a2.gp import ResidualGP

    g = ResidualGP(seed=seed, device=device).fit(frame, ratios)
    return (lambda Xq, Rq: Xq[:, 3] / Rq + g.predict(Xq, Rq)), {"hyp": g.describe(), "fit_s": g.fit_seconds, "_gp": g}


# ------------------------------------------------------------------ metrics
def rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else float("nan")


def summary(frame, source, pred):
    y, m = frame[TARGET].to_numpy(float), frame[FEATURES[3]].to_numpy(float)
    off = source != "csv"
    out = {"overall": rmse(y, pred), "csv": rmse(y[~off], pred[~off]), "offgrid": rmse(y[off], pred[off])}
    for s in ("V2", "V2b", "AL"):
        k = source == s
        out[f"src_{s}"] = rmse(y[k], pred[k])
    for name, lo, hi in BINS:
        k = off & (m >= lo) & (m < hi)
        out[f"off_bin_{name}"] = rmse(y[k], pred[k])
        out[f"n_off_bin_{name}"] = int(k.sum())
    return out


def sweep_nodes(frame, source):
    """3 fixed off-grid (HA, N_eq) pairs (angle quantiles 0.2/0.5/0.8 of the off-grid conditions) x 200 log d."""
    offc = frame[source != "csv"][COND].drop_duplicates().sort_values(COND[0]).to_numpy(float)
    picks = [offc[int(q * (len(offc) - 1))] for q in (0.2, 0.5, 0.8)]
    ds = np.round(np.exp(np.linspace(LD0, LD1, N_D)), 4)
    return [(float(p[0]), float(p[1])) for p in picks], ds


def smooth_check(predict, pairs, ds, rmap):
    res = {}
    for ha, f in pairs:
        R = np.array([rmap[(round(ha, 6), round(f, 6), round(float(d), 6))] for d in ds])
        for tm in (2.0, 4.0):
            X = np.column_stack([np.full(N_D, ha), np.full(N_D, f), ds, np.full(N_D, tm)])
            p = predict(X, R)
            st = np.abs(np.diff(p))
            med = float(np.median(st))
            res[f"HA{ha:g}_N{f:g}_tm{tm:g}"] = {
                "max_step": float(st.max()), "median_step": med,
                "max_over_median": float(st.max() / med) if med > 0 else float("inf"),
                "total_variation": float(st.sum()), "net_change": float(abs(p[-1] - p[0])),
                "curve": [round(float(v), 4) for v in p]}
    vals = [v["max_over_median"] for v in res.values()]
    return {"per_curve": res, "worst_max_over_median": float(np.max(vals)), "median_max_over_median": float(np.median(vals))}


def mono_check(predict, frame, ratios_map):
    conds = frame[COND].drop_duplicates().to_numpy(float)
    sup = frame.groupby(COND)[FEATURES[3]].max()
    n = len(OD_GRID)
    X = np.column_stack([np.repeat(conds, n, axis=0), np.tile(OD_GRID, len(conds))])
    R = np.repeat([ratios_map[tuple(np.round(c, 6))] for c in conds], n)
    p = predict(X, R).reshape(len(conds), n)
    drop = np.maximum.accumulate(p, axis=1) - p  # largest fall below the running max
    bad_full = drop.max(1) > 0.01
    bad_sup = np.array([drop[i, OD_GRID <= sup.loc[tuple(c)] + 1e-9].max() > 0.01 for i, c in enumerate(conds)])
    return {"frac_full_0_8": float(bad_full.mean()), "frac_in_support": float(bad_sup.mean()),
            "n_conditions": int(len(conds)), "max_drop": float(drop.max())}


# ------------------------------------------------------------------ main
def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["ET_direct", "MLP_a", "MLP_b", "MLP_c", "GP_all"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--no-checks", action="store_true")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame, source = merged(include_selection=True)
    frame = frame.reset_index(drop=True)
    ratios = ratios_for_frame(frame)
    pairs, ds = sweep_nodes(frame, source)
    sweep = node_ratios_for([(h, f, float(d)) for h, f in pairs for d in ds], workers=8, cache=SWEEP_CACHE)
    rmap = {tuple(np.round(c, 6)): float(r) for c, r in zip(
        pd.concat([sweep, ratios])[COND].to_numpy(float), pd.concat([sweep, ratios])["R"].to_numpy(float))}
    X_all = frame[FEATURES].to_numpy(float)
    R_all = np.array([rmap[tuple(np.round(c, 6))] for c in X_all[:, :3]])
    y = frame[TARGET].to_numpy(float)
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"models": {}}
    doc["settings"] = {"rows": len(frame), "conditions": int(frame[COND].drop_duplicates().shape[0]),
                       "sources": pd.Series(source).value_counts().to_dict(), "folds": 5, "split_seeds": a.seeds,
                       "device": device, "mlp_inputs": INPUT_DOC, "mlp_train": MLP_TRAIN, "mlp_variants": MLP_VARIANTS,
                       "et": "SPECS['C_add'], 350 trees, per-fold seed = split seed + k (as grouped_cv_et)",
                       "gp": "training.a2.gp.ResidualGP defaults (inputs='base', N_HYP 4000, 300 iters), seed = split seed + k",
                       "sweep_pairs": pairs, "sweep_d": [float(ds[0]), float(ds[-1]), N_D],
                       "clip_metrics": OD_RANGE, "checks": "raw (unclipped) predictions of a fit on all rows, seed SEED"}
    fitters = {"ET_direct": fitter_et, "GP_all": fitter_gp, **{k: make_fitter_mlp(v) for k, v in MLP_VARIANTS.items()}}
    for name in a.models:
        fit = fitters[name]
        kw = (lambda s: {"source": s}) if name.startswith("MLP") else (lambda s: {})
        entry = {"per_seed": {}, "fold_info": {}}
        t0 = time.perf_counter()
        for seed in a.seeds:
            pred = np.empty(len(frame))
            info = []
            for k, (tr, va) in enumerate(cv_splits(frame, 5, seed), start=1):
                p, inf = fit(frame.iloc[tr].reset_index(drop=True), ratios, seed + k, device, **kw(source[tr]))
                pred[va] = np.clip(p(X_all[va], R_all[va]), *OD_RANGE)
                if "_gp" in inf:
                    inf.pop("_gp").release()
                info.append(inf)
                torch.cuda.empty_cache()
            entry["per_seed"][str(seed)] = summary(frame, source, pred)
            entry["fold_info"][str(seed)] = info
            log(f"{name} seed {seed}: overall {entry['per_seed'][str(seed)]['overall']:.4f} "
                f"csv {entry['per_seed'][str(seed)]['csv']:.4f} offgrid {entry['per_seed'][str(seed)]['offgrid']:.4f} "
                f"({time.perf_counter() - t0:.0f} s)")
        entry["cv_seconds"] = time.perf_counter() - t0
        keys = entry["per_seed"][str(a.seeds[0])].keys()
        entry["mean"] = {k: float(np.mean([entry["per_seed"][str(s)][k] for s in a.seeds])) for k in keys}
        entry["sd"] = {k: float(np.std([entry["per_seed"][str(s)][k] for s in a.seeds], ddof=1)) if len(a.seeds) > 1 else None
                       for k in keys}
        if not a.no_checks:
            t1 = time.perf_counter()
            p, inf = fit(frame, ratios, SEED, device, **kw(source))
            entry["smooth"] = smooth_check(p, pairs, ds, rmap)
            entry["monotonic"] = mono_check(p, frame, rmap)
            if "_gp" in inf:
                inf.pop("_gp").release()
            entry["check_seconds"] = time.perf_counter() - t1
            log(f"{name} smooth worst {entry['smooth']['worst_max_over_median']:.1f} "
                f"mono {entry['monotonic']['frac_full_0_8']:.3f}/{entry['monotonic']['frac_in_support']:.3f}")
        doc["models"][name] = entry
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
