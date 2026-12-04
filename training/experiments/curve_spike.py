"""SPIKE C (throwaway): curve-level, monotone-by-construction residual model; grouped CV only.

    python -m training.experiments.curve_spike [--variants ...] [--seeds 1 2 3]

One curve per condition (HA, N_eq, d), K = 10 coefficients c, two parametrisations:
  mode "inv" (final): the MEASURED curve of tau_true s in [0, 8]
        h(s) = R * int_0^s exp(g(z)) dz,  g = sum_j c_j B_j(s)   (cubic B-splines, uniform knots on [0, 8])
      and tau_true = f(tau_meas) = h^{-1}(tau_meas): exact inverse of the piecewise-linear h on a 321-point
      s grid (trapezoid cumulative integral). f(0) = 0, f strictly increasing, g = 0 gives tau_meas / R.
      Domain [0, 8] is the same for every condition, so all coefficients are identified by the 17 points.
      tau_meas > h(8) extrapolates linearly from the last grid segment (metrics clip to 8).
  mode "fwd" (as suggested in the brief): tau_true = (1/R) int_0^m exp(g(u)) du, g = sum c_j B_j(ln(1+u)),
      knots uniform in ln(1+u) on [0, ln 9], Gauss-Legendre Q = 24 per row.
Coefficient penalty: lam1 * mean (c_{j+1} - c_j)^2 + lam0 * mean c_j^2 (MODES). Loss: MSE of clip(f, 0, 8).

Condition -> c:
  CMLP_*  end-to-end ensemble MLP (5 members, batched, last layer zero-initialised = naive start), loss over all
          rows of the training conditions + penalty; early stop per member on an inner grouped split (1/7 conds).
  CGP_*   two-stage: per-condition penalised LS fit of c (each condition independently; a held-out condition's own
          fit is never used), then one exact GP (training.a2.gp.ResidualGP hyper-fit + posterior: Matern-5/2 ARD,
          linear mean) per coefficient.
Inputs:  raw = HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), R
         G   = (alpha/theta_c)/9, ln theta_c scaled, ln x scaled, ln(x theta_c) scaled, R
         theta_c = atan(1/(2 N_eq)) [rad], alpha = HA [rad], x = pi d / lambda, lambda = 0.525 um
         (training.nunes.compare.WAVELENGTH_UM; medium index 1.000298 ignored).
Baselines rerun on the same folds for pairing: ET_direct, MLP_a (training.experiments.smooth_spike).
Writes training/results/experiments/curve_spike.json. V2c / G data are never read.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from training.experiments import smooth_spike as S
from training.nunes.compare import WAVELENGTH_UM

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "curve_spike.json"
K = 10
DEG = 3
VMAX = math.log(9.0)
Q = 24
GCLAMP = (-6.0, 6.0)
TRUE_BINS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8.01)]
MODES = {"inv": {"K": K, "lam1": 1e-4, "lam0": 1e-5, "lam1_stage1": 0.3},
         "fwd": {"K": K, "lam1": 1e-3, "lam0": 1e-4, "lam1_stage1": 1e-3}}
# lam1_stage1 (CGP stage-1 smoothness) and CMLP lr 1e-2 were chosen on the INNER split of outer fold (seed 1, k 1)
# only (probe: lam1_stage1 1e-4 .. 3, CMLP lr 3e-3 / 1e-2, CMLP lam1 1e-4 / 1e-2 / 1e-1).
CMLP_TRAIN = {"ensemble": 5, "width": 128, "depth": 3, "act": "SiLU", "opt": "AdamW", "lr": 1e-2,
              "weight_decay": 1e-4, "max_steps": 6000, "patience": 500, "full_batch": True,
              "schedule": "cosine to 2%", "last_layer_init": "zero (start = naive tau_meas/R)",
              "inner_val": "smooth_spike.inner_split (1/7 of training-fold conditions), early stop per member"}
STAGE1 = {"opt": "Adam lr 0.05 cosine, 3000 full-batch steps, all conditions at once", "penalty": "per mode (MODES)"}
M_GRID = 321
S_GRID = np.linspace(0.0, 8.0, M_GRID)
DS = 8.0 / (M_GRID - 1)
_KN = {"inv": np.r_[[0.0] * DEG, np.linspace(0, 8.0, K - DEG + 1), [8.0] * DEG],
       "fwd": np.r_[[0.0] * DEG, np.linspace(0, VMAX, K - DEG + 1), [VMAX] * DEG]}
_GL_X, _GL_W = np.polynomial.legendre.leggauss(Q)
_GL_X, _GL_W = 0.5 * (_GL_X + 1), 0.5 * _GL_W  # on [0, 1], sum w = 1
BS_INV = BSpline.design_matrix(S_GRID, _KN["inv"], DEG).toarray()  # (M, K)


def log(m):
    print(m, flush=True)


def basis_fwd(u: np.ndarray) -> np.ndarray:
    v = np.clip(np.log1p(np.asarray(u, float)), 0, VMAX)
    return BSpline.design_matrix(v.ravel(), _KN["fwd"], DEG).toarray().reshape(*np.shape(u), K)


class Curve:
    """Row predictions tau_true(m | c of the row's condition) in torch, both modes."""

    def __init__(self, mode, device):
        import torch

        self.mode, self.dev, self.torch = mode, device, torch
        self.lam1, self.lam0 = MODES[mode]["lam1"], MODES[mode]["lam0"]
        self.Bs = torch.as_tensor(BS_INV, dtype=torch.float32, device=device)
        self.w = torch.as_tensor(_GL_W, dtype=torch.float32, device=device)

    def T(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32, device=self.dev)

    def prep(self, m):
        out = {"m": self.T(m)}
        if self.mode == "fwd":
            out["Bq"] = self.T(basis_fwd(np.asarray(m, float)[:, None] * _GL_X[None, :]))
        return out

    def rows(self, c, Rc, loc, P):
        """c (E, nc, K), Rc (nc,), loc (n,) long into nc, P = prep(m) -> (E, n)."""
        torch = self.torch
        m = P["m"]
        if self.mode == "fwd":
            g = torch.einsum("nqk,enk->enq", P["Bq"], c[:, loc]).clamp(*GCLAMP)
            return m / Rc[loc] * (torch.exp(g) @ self.w)
        e = torch.exp((c @ self.Bs.T).clamp(*GCLAMP))  # (E, nc, M)
        h = torch.cat([torch.zeros_like(e[..., :1]), torch.cumsum(0.5 * (e[..., 1:] + e[..., :-1]) * DS, -1)], -1)
        hr = (h * Rc[None, :, None])[:, loc].contiguous()  # (E, n, M)
        mm = m[None, :, None].expand(hr.shape[0], -1, 1).contiguous()
        idx = torch.searchsorted(hr, mm).clamp(1, M_GRID - 1)
        hl, hh = hr.gather(2, idx - 1)[..., 0], hr.gather(2, idx)[..., 0]
        return ((idx[..., 0] - 1).float() + (m[None] - hl) / (hh - hl).clamp_min(1e-9)) * DS

    def penalty(self, c, lam1=None):
        torch = self.torch
        return (self.lam1 if lam1 is None else lam1) * (torch.diff(c, dim=-1) ** 2).mean(-1) + self.lam0 * (c ** 2).mean(-1)

    def predict_np(self, cm, Rc, m):
        """cm (E, n, K) per row, Rc (n,), m (n,) -> ensemble mean of the member curves (raw, unclipped)."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(m), 10_000):
                sl = slice(s, s + 10_000)
                n = len(m[sl])
                p = self.rows(self.T(cm[:, sl]), self.T(Rc[sl]), torch.arange(n, device=self.dev), self.prep(m[sl]))
                out.append(p.mean(0).cpu().numpy().astype(float))
        return np.concatenate(out)


# ------------------------------------------------------------------ condition inputs
def cond_inputs(C: np.ndarray, R: np.ndarray, kind: str) -> np.ndarray:
    ha, n, d = C[:, 0], C[:, 1], C[:, 2]
    if kind == "raw":
        return np.column_stack([ha / 30, (n - 1) / 7, (np.log(d) - S.LD0) / (S.LD1 - S.LD0), R]).astype(np.float32)
    th = np.arctan(1 / (2 * n))
    x = np.pi * d / WAVELENGTH_UM
    lt0, lt1 = math.log(math.atan(1 / 16)), math.log(math.atan(0.5))
    lx0, lx1 = math.log(math.pi * 2.5 / WAVELENGTH_UM), math.log(math.pi * 21.5 / WAVELENGTH_UM)
    lxt0, lxt1 = lx0 + lt0, lx1 + lt1
    return np.column_stack([np.radians(ha) / th / 9, (np.log(th) - lt0) / (lt1 - lt0), (np.log(x) - lx0) / (lx1 - lx0),
                            (np.log(x * th) - lxt0) / (lxt1 - lxt0), R]).astype(np.float32)


G_DOC = ("(alpha/theta_c)/9, (ln theta_c - ln atan(1/16))/(ln atan(1/2) - ln atan(1/16)), "
         "(ln x - ln x(2.5um))/(ln x(21.5um) - ln x(2.5um)), ln(x theta_c) scaled on the same end points, R; "
         "theta_c = atan(1/(2 N_eq)), alpha = HA in rad, x = pi d / 0.525 um")
RAW_DOC = "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), R"


# ------------------------------------------------------------------ data / fitters
class Data:
    def __init__(self, frame, R_all):
        C = frame[S.COND].to_numpy(float)
        keys, inv = np.unique(np.round(C, 6), axis=0, return_inverse=True)
        self.conds, self.ci = keys, inv.ravel()
        self.m = frame[S.FEATURES[3]].to_numpy(float)
        self.y = frame[S.TARGET].to_numpy(float)
        self.R = R_all
        self.Rc = np.zeros(len(keys))
        self.Rc[self.ci] = R_all


def stage1(D: Data, cv: Curve, steps=3000, lr=0.05):
    """Per-condition penalised LS fit of c for every condition at once (independent problems)."""
    torch = cv.torch
    ci = torch.as_tensor(D.ci, device=cv.dev)
    P, y, Rc = cv.prep(D.m), cv.T(D.y), cv.T(D.Rc)
    nc = len(D.conds)
    cnt = torch.bincount(ci, minlength=nc).float()
    c = torch.zeros(1, nc, K, device=cv.dev, requires_grad=True)
    opt = torch.optim.Adam([c], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        p = cv.rows(c, Rc, ci, P)[0].clamp(*S.OD_RANGE)
        se = torch.zeros(nc, device=cv.dev).index_add_(0, ci, (p - y) ** 2) / cnt
        loss = (se + cv.penalty(c[0], MODES[cv.mode]["lam1_stage1"])).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        p = cv.rows(c, Rc, ci, P)[0].cpu().numpy().astype(float)
    return c.detach()[0].cpu().numpy().astype(float), p


class EnsMLPK(S.EnsMLP):
    """smooth_spike.EnsMLP with n_out outputs and a zero last layer."""

    def __init__(self, n_in, width, depth, E, seed, device, n_out):
        import torch

        g = torch.Generator().manual_seed(seed)
        dims = [n_in] + [width] * depth + [n_out]
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            w = (torch.rand(E, a, b, generator=g) * 2 - 1) * math.sqrt(6.0 / (a + b))
            if i == len(dims) - 2:
                w = w * 0.0
            self.W.append(w.to(device).requires_grad_(True))
            self.b.append(torch.zeros(E, 1, b, device=device, requires_grad=True))
        self.E = E

    def __call__(self, x):
        import torch.nn.functional as F

        h = x if x.dim() == 3 else x.unsqueeze(0).expand(self.E, -1, -1)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = F.silu(h)
        return h  # (E, n, K)


def fit_cmlp(D: Data, cv: Curve, tr_rows, frame_tr, kind, seed):
    """End-to-end ensemble MLP condition -> c. Returns coefs(Zc) -> (E, n, K), info."""
    torch = cv.torch
    cfg = CMLP_TRAIN
    fi, vi = S.inner_split(frame_tr, seed)
    Zc_all = cond_inputs(D.conds, D.Rc, kind)

    def pack(rows):
        cu, loc = np.unique(D.ci[rows], return_inverse=True)
        return (cv.T(Zc_all[cu]), torch.as_tensor(loc.ravel(), device=cv.dev), cv.prep(D.m[rows]),
                cv.T(D.Rc[cu]), cv.T(D.y[rows]))

    zf, lf, Pf, Rf, yf = pack(tr_rows[fi])
    zv, lv, Pv, Rv, yv = pack(tr_rows[vi])
    E = cfg["ensemble"]
    net = EnsMLPK(Zc_all.shape[1], cfg["width"], cfg["depth"], E, seed, cv.dev, K)
    opt = torch.optim.AdamW(net.params(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_st = cfg["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * e / n_st)))
    best = torch.full((E,), float("inf"), device=cv.dev)
    best_state = [p.detach().clone() for p in net.params()]
    best_ep, stale = np.zeros(E, int), np.zeros(E, int)
    st = 0
    for st in range(1, n_st + 1):
        c = net(zf)  # (E, ncf, K)
        p = cv.rows(c, Rf, lf, Pf).clamp(*S.OD_RANGE)
        loss = (((p - yf) ** 2).mean(1) + cv.penalty(c).mean(1)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            vl = ((cv.rows(net(zv), Rv, lv, Pv).clamp(*S.OD_RANGE) - yv) ** 2).mean(1)
            imp = vl < best - 1e-7
            if imp.any():
                best = torch.where(imp, vl, best)
                for bp, q in zip(best_state, net.params()):
                    bp[imp] = q.detach()[imp]
            impn = imp.cpu().numpy()
            best_ep[impn] = st
            stale = np.where(impn, 0, stale + 1)
        if (stale >= cfg["patience"]).all():
            break
    with torch.no_grad():
        for bp, q in zip(best_state, net.params()):
            q.copy_(bp)

    def coefs(Zc):
        with torch.no_grad():
            return net(cv.T(Zc)).cpu().numpy().astype(float)

    return coefs, {"best_steps": best_ep.tolist(), "steps_run": st}


def fit_cgp(Zc_tr, Ctr, seed, device):
    """One exact GP per coefficient (ResidualGP hyper-fit + posterior). Returns coefs(Zc) -> (1, n, K)."""
    import torch
    from training.a2.gp import ResidualGP, _matern52

    gps, hyps = [], []
    for j in range(K):
        g = ResidualGP(seed=seed + 101 * j, device=device)
        g.Z, g.t = Zc_tr.astype(float), Ctr[:, j].astype(float)
        g.hyp = g._fit_hyp(g.Z, g.t)
        g._cache = {}
        g._posterior()
        gps.append(g)
        hyps.append(g.describe())

    def coefs(Zc):
        out = np.empty((len(Zc), K))
        with torch.no_grad():
            for j, g in enumerate(gps):
                c = g._cache
                B = torch.tensor(np.asarray(Zc, float), dtype=torch.float64, device=c["dev"])
                out[:, j] = (c["w"][0] + B @ c["w"][1:] + c["s2"] * _matern52(B, c["A"], c["ls"]) @ c["alpha"]).cpu().numpy()
        return out[None]

    def release():
        for g in gps:
            g.release()

    return coefs, {"hyp": hyps}, release


# ------------------------------------------------------------------ metrics / checks
def metrics(frame, source, pred):
    y = frame[S.TARGET].to_numpy(float)
    off = source != "csv"
    out = S.summary(frame, source, pred)
    for grp, msk in (("off", off), ("csv", ~off)):
        for lo, hi in TRUE_BINS:
            k = msk & (y >= lo) & (y < hi)
            out[f"{grp}_true_{lo}-{int(hi)}"] = S.rmse(y[k], pred[k])
        k = msk & (y >= 1)
        out[f"{grp}_relrmse_true_ge1"] = float(np.sqrt(np.mean(((pred[k] - y[k]) / y[k]) ** 2)))
    return out


def cond_curve_predict(D: Data, cv: Curve, coefs_fn, Zc_all, m, cidx):
    return cv.predict_np(coefs_fn(Zc_all[cidx]), D.Rc[cidx], m)


def mono_extrap_check(D: Data, cv: Curve, coefs_fn, Zc_all, sup):
    """Raw predictions on the tau_meas grid [0, 8] of every condition: monotone violations + extrapolation size."""
    grid = S.OD_GRID
    nc = len(D.conds)
    cidx = np.repeat(np.arange(nc), len(grid))
    p = cond_curve_predict(D, cv, coefs_fn, Zc_all, np.tile(grid, nc), cidx).reshape(nc, len(grid))
    dif = np.diff(p, axis=1)
    at_sup1 = np.array([np.interp(min(sup[i] + 1, 8), grid, p[i]) for i in range(nc)])
    return {"n_conditions": nc, "n_grid": len(grid), "min_step": float(dif.min()), "n_neg_steps": int((dif < 0).sum()),
            "n_neg_steps_below_-1e-6": int((dif < -1e-6).sum()), "f0_max_abs": float(np.abs(p[:, 0]).max()),
            "pred_at_sup_plus1_median": float(np.median(at_sup1)), "pred_at_sup_plus1_max": float(at_sup1.max()),
            "pred_at_8_median": float(np.median(p[:, -1])), "pred_at_8_max": float(p[:, -1].max()),
            "frac_at_8_over_50": float((p[:, -1] > 50).mean()), "nonfinite": int((~np.isfinite(p)).sum())}


# ------------------------------------------------------------------ main
VARIANTS = ["CMLP_inv_raw", "CMLP_inv_G", "CGP_inv_raw", "CGP_inv_G", "CMLP_fwd_raw"]
BASELINES = ["ET_direct", "MLP_a"]


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=BASELINES + VARIANTS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-checks", action="store_true")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame, source = S.merged(include_selection=True)
    frame = frame.reset_index(drop=True)
    source = np.asarray(source)
    ratios = S.ratios_for_frame(frame)
    rmap = {tuple(np.round(c, 6)): float(r) for c, r in zip(ratios[S.COND].to_numpy(float), ratios["R"].to_numpy(float))}
    X_all = frame[S.FEATURES].to_numpy(float)
    R_all = np.array([rmap[tuple(np.round(c, 6))] for c in X_all[:, :3]])
    D = Data(frame, R_all)
    sup = np.zeros(len(D.conds))
    np.maximum.at(sup, D.ci, D.m)
    curves = {md: Curve(md, device) for md in MODES}
    off = source != "csv"
    doc = {"models": {}}
    s1, c1 = {}, {}
    for md, cv in curves.items():
        if not any(f"_{md}_" in v for v in a.variants):
            continue
        t0 = time.perf_counter()
        c1[md], p1 = stage1(D, cv)
        p1 = np.clip(p1, *S.OD_RANGE)
        s1[md] = {"seconds": time.perf_counter() - t0, "insample_rmse_all": S.rmse(D.y, p1),
                  "insample_rmse_csv": S.rmse(D.y[~off], p1[~off]), "insample_rmse_off": S.rmse(D.y[off], p1[off]),
                  "coef_abs_max": float(np.abs(c1[md]).max()),
                  **{f"insample_true_{lo}-{int(hi)}": S.rmse(D.y[(D.y >= lo) & (D.y < hi)], p1[(D.y >= lo) & (D.y < hi)])
                     for lo, hi in TRUE_BINS}}
        log(f"stage1 {md} per-condition fit (representation floor, in-sample): {s1[md]}")
    doc["settings"] = {"rows": len(frame), "conditions": len(D.conds), "folds": 5, "split_seeds": a.seeds,
                       "device": device, "K": K, "degree": DEG, "modes": MODES,
                       "knots": {k: v.tolist() for k, v in _KN.items()}, "inv_grid": [0, 8, M_GRID],
                       "fwd_Q_gauss_legendre": Q, "g_clamp": GCLAMP,
                       "curve_inv": "tau_meas = h(s) = R int_0^s exp(sum c_j B_j(z)) dz, s = tau_true; f = h^-1",
                       "curve_fwd": "tau_true = (1/R) int_0^tau_meas exp(sum c_j B_j(ln(1+u))) du",
                       "loss": "MSE of clip(f, 0, 8) vs tau_true + coefficient penalty",
                       "inputs_raw": RAW_DOC, "inputs_G": G_DOC, "cmlp_train": CMLP_TRAIN, "stage1": STAGE1,
                       "cgp": "ResidualGP._fit_hyp (N_HYP 4000 -> all train conds, 300 iters) + posterior, one GP per coefficient",
                       "stage1_floor (with lam1_stage1)": s1, "metrics_clip": S.OD_RANGE}
    oof = {}
    for name in a.variants:
        entry = {"per_seed": {}, "fold_info": {}}
        t1 = time.perf_counter()
        md = name.split("_")[1] if name.startswith("C") else None
        kind = name.split("_")[-1]
        for seed in a.seeds:
            pred = np.empty(len(frame))
            info = []
            for k, (tr, va) in enumerate(S.cv_splits(frame, 5, seed), start=1):
                fs = seed + k
                ftr = frame.iloc[tr].reset_index(drop=True)
                if name == "ET_direct":
                    p, inf = S.fitter_et(ftr, ratios, fs, device)
                    pv = p(X_all[va], R_all[va])
                elif name == "MLP_a":
                    p, inf = S.make_fitter_mlp(S.MLP_VARIANTS["MLP_a"])(ftr, ratios, fs, device, source=source[tr])
                    pv = p(X_all[va], R_all[va])
                elif name.startswith("CMLP"):
                    cf, inf = fit_cmlp(D, curves[md], tr, ftr, kind, fs)
                    pv = cond_curve_predict(D, curves[md], cf, cond_inputs(D.conds, D.Rc, kind), D.m[va], D.ci[va])
                else:
                    Zc = cond_inputs(D.conds, D.Rc, kind)
                    ctr = np.unique(D.ci[tr])
                    cf, inf, rel = fit_cgp(Zc[ctr], c1[md][ctr], fs, device)
                    pv = cond_curve_predict(D, curves[md], cf, Zc, D.m[va], D.ci[va])
                    rel()
                pred[va] = np.clip(pv, *S.OD_RANGE)
                info.append(inf)
                torch.cuda.empty_cache()
            oof[(name, seed)] = pred
            entry["per_seed"][str(seed)] = metrics(frame, source, pred)
            entry["fold_info"][str(seed)] = info
            r = entry["per_seed"][str(seed)]
            log(f"{name} seed {seed}: overall {r['overall']:.4f} csv {r['csv']:.4f} offgrid {r['offgrid']:.4f} "
                f"off_true {[round(r[f'off_true_{lo}-{int(hi)}'], 3) for lo, hi in TRUE_BINS]} "
                f"({time.perf_counter() - t1:.0f} s)")
        entry["cv_seconds"] = time.perf_counter() - t1
        keys = entry["per_seed"][str(a.seeds[0])].keys()
        entry["mean"] = {k: float(np.mean([entry["per_seed"][str(s)][k] for s in a.seeds])) for k in keys}
        entry["sd"] = {k: float(np.std([entry["per_seed"][str(s)][k] for s in a.seeds], ddof=1)) if len(a.seeds) > 1
                       else None for k in keys}
        if md is not None and not a.no_checks:  # full fit on all rows: monotone / extrapolation / d-smoothness
            t2 = time.perf_counter()
            Zc = cond_inputs(D.conds, D.Rc, kind)
            if name.startswith("CMLP"):
                cf, _ = fit_cmlp(D, curves[md], np.arange(len(frame)), frame, kind, S.SEED)
                rel = lambda: None
            else:
                cf, _, rel = fit_cgp(Zc, c1[md], S.SEED, device)
            entry["monotone_extrap"] = mono_extrap_check(D, curves[md], cf, Zc, sup)
            pairs, ds = S.sweep_nodes(frame, source)
            sw = S.node_ratios_for([(h, f, float(d)) for h, f in pairs for d in ds], workers=8, cache=S.SWEEP_CACHE)
            smap = {tuple(np.round(c, 6)): float(r) for c, r in zip(sw[S.COND].to_numpy(float), sw["R"].to_numpy(float))}

            def pfun(Xq, Rq, cf=cf, md=md, kind=kind):
                return curves[md].predict_np(cf(cond_inputs(Xq[:, :3], Rq, kind)), Rq, Xq[:, 3])

            sm = S.smooth_check(pfun, pairs, ds, smap)
            entry["smooth_d"] = {"worst_max_over_median": sm["worst_max_over_median"],
                                 "median_max_over_median": sm["median_max_over_median"],
                                 "per_curve": {k: {kk: vv for kk, vv in v.items() if kk != "curve"}
                                               for k, v in sm["per_curve"].items()}}
            rel()
            entry["check_seconds"] = time.perf_counter() - t2
            log(f"{name} checks: {entry['monotone_extrap']} smooth worst {sm['worst_max_over_median']:.1f}")
        doc["models"][name] = entry
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    pair = {}
    for name in a.variants:
        for base in BASELINES:
            if name == base or (base, a.seeds[0]) not in oof:
                continue
            dd = {}
            for s in a.seeds:
                mv, mb = metrics(frame, source, oof[(name, s)]), metrics(frame, source, oof[(base, s)])
                for kk in mv:
                    if not kk.startswith("n_"):
                        dd.setdefault(kk, []).append(mv[kk] - mb[kk])
            pair[f"{name}-{base}"] = {kk: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
                                      for kk, v in dd.items()}
    doc["paired_delta"] = pair
    a.out.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
