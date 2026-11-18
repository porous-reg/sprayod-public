"""Experiment: Nunes (2026) single-scattering baseline + ML residual (multiple scattering).

Run from the repo root:  python -m training.experiments.physics_residual [--et-only]
Writes training/results/experiments/physics_residual.json.

Candidates (train on V1 train, score on the identical 2,856-row V1 holdout):
  A   baseline: tau_true target for Extra Trees, tau_true - tau_meas for the MLP (= fit_hybrid)
  A'  control: residual tau_true - tau_meas for both parts (no physics)
  B   multiplicative: t = (tau_true + c) / (naive + c), naive = tau_meas / R, c = C_MULT
      (c keeps t finite at tau_meas = tau_true = 0; prediction (naive + c) * t_hat - c)
  C   additive: t = tau_true - naive
  D   feature only: A with R added as a feature
R = Nunes pyramid_tan ratio tau_meas/tau_true of the condition (training/nunes/compare.py).
Features for B/C: 4 base + R + naive. Extra Trees for all; the hybrid (ET + Fourier
residual MLP, fit_hybrid's recipe with a pluggable target) for A and the CV-best one or two.

Candidate choice for the hybrid stage uses grouped 5-fold CV on V1 train only. All
holdout scores are post hoc: the holdout was already used to select the shipped model.
This module does not touch src/sprayod/models, the selftest or golden files.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from training.data import FEATURES, SEED, TARGET, cv_folds, load_dataset, split_conditions
from training.metrics import metrics

HA, FS, DIA, MEAS = FEATURES
COND = [HA, FS, DIA]
OD_RANGE = (0.0, 8.0)
OD_GRID = np.arange(0, 8.0001, 0.05)
C_MULT = 0.05
MAIN_RESULTS = Path(r"B:\FTP\DJSHS\sprayod\training\results")
RATIOS_CSV = Path(os.environ.get("SPRAYOD_NUNES_RATIOS", MAIN_RESULTS / "v4" / "nunes_ratios.csv"))
LUT_NPZ = MAIN_RESULTS / "lut_v1_eval_table.npz"
OUT = Path(__file__).resolve().parents[1] / "results" / "experiments" / "physics_residual.json"
PROBLEM_CONDITIONS = ((0.0, 5.0, 21.5), (0.0, 1.0, 6.287), (0.0, 1.0, 8.549))
DIAMETER_GRID = (2.5, 3.4, 4.623, 6.287, 8.549, 11.626, 15.81, 21.5)


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- physics input
def load_ratios(path: Path = RATIOS_CSV, illumination: str = "pyramid_tan") -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df[COND].astype(float).copy()
    out["R"] = df[f"ratio_{illumination}"].astype(float)
    if not ((out["R"] > 0) & (out["R"] <= 1)).all():
        raise ValueError("non-physical Nunes ratio in table")
    return out


def lookup_ratio(X: np.ndarray, ratios: pd.DataFrame) -> np.ndarray:
    """Nunes ratio per row of X (FEATURES order); KeyError if a condition is missing."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    key = {tuple(np.round(r, 6)): v for r, v in zip(ratios[COND].to_numpy(), ratios["R"].to_numpy())}
    conds, inv = np.unique(np.round(X[:, :3], 6), axis=0, return_inverse=True)
    vals = np.array([key[tuple(c)] for c in conds])
    return vals[inv.ravel()]


# ---------------------------------------------------------------- target specs
@dataclass(frozen=True)
class Target:
    name: str
    encode: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # (y, meas, naive) -> t
    decode: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # (t, meas, naive) -> y


TARGETS = {
    "true": Target("true", lambda y, m, n: y, lambda t, m, n: t),
    "resid_meas": Target("resid_meas", lambda y, m, n: y - m, lambda t, m, n: m + t),
    "resid_naive": Target("resid_naive", lambda y, m, n: y - n, lambda t, m, n: n + t),
    "mult_naive": Target(
        "mult_naive",
        lambda y, m, n: (y + C_MULT) / (n + C_MULT),
        lambda t, m, n: (n + C_MULT) * t - C_MULT,
    ),
}


@dataclass(frozen=True)
class Spec:
    name: str
    extras: tuple[str, ...]  # subset of ("R", "naive", "log_meas")
    et_target: str
    nn_target: str


SPECS = {
    "A_baseline": Spec("A_baseline", (), "true", "resid_meas"),
    "A_resid_control": Spec("A_resid_control", (), "resid_meas", "resid_meas"),
    "B_mult": Spec("B_mult", ("R", "naive"), "mult_naive", "mult_naive"),
    "B_mult_R": Spec("B_mult_R", ("R",), "mult_naive", "mult_naive"),
    "C_add": Spec("C_add", ("R", "naive"), "resid_naive", "resid_naive"),
    "C_add_R": Spec("C_add_R", ("R",), "resid_naive", "resid_naive"),
    "D_feature": Spec("D_feature", ("R",), "true", "resid_meas"),
    "D_feature_resid": Spec("D_feature_resid", ("R", "naive"), "resid_meas", "resid_meas"),
}


def design(X: np.ndarray, R: np.ndarray, extras: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(model input matrix, naive = tau_meas / R)."""
    X = np.asarray(X, dtype=float)
    naive = X[:, 3] / R
    cols = [X]
    for e in extras:
        cols.append({"R": R, "naive": naive, "log_meas": np.log(X[:, 3] + 0.01)}[e][:, None])
    return np.hstack(cols), naive


# ---------------------------------------------------------------- model fitting
def _fit_et(Z: np.ndarray, t: np.ndarray, seed: int, n_estimators: int):
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(n_estimators=n_estimators, max_features=1.0, min_samples_leaf=1,
                               random_state=seed, n_jobs=-1).fit(Z, t)


@dataclass
class NN:
    scaler: object
    mean: float
    scale: float
    nets: list
    device: str
    best_epochs: list[int]

    def predict(self, Z: np.ndarray) -> np.ndarray:
        import torch

        z = torch.from_numpy(self.scaler.transform(Z.astype(np.float32)).astype(np.float32)).to(self.device)
        out = []
        for net in self.nets:
            net.eval()
            with torch.inference_mode():
                out.append(net(z).cpu().numpy().astype(float) * self.scale + self.mean)
        return np.mean(out, axis=0)


def _fit_nn(frame: pd.DataFrame, Z: np.ndarray, t: np.ndarray, seeds, split_seed: int, device: str,
            max_epochs: int = 450, patience: int = 45, batch_size: int = 512,
            lr: float = 1.0e-3, weight_decay: float = 2.0e-5) -> NN:
    """fit_neural (training/hybrid.py) with an arbitrary input matrix and target."""
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch import nn

    from training.hybrid import FourierResidualMLP, set_seed
    from training.models import grouped_inner_split

    torch.use_deterministic_algorithms(True, warn_only=True)
    fi, vi = grouped_inner_split(frame, split_seed)
    scaler = StandardScaler().fit(Z[fi].astype(np.float32))
    zf = scaler.transform(Z[fi].astype(np.float32)).astype(np.float32)
    zv = scaler.transform(Z[vi].astype(np.float32)).astype(np.float32)
    mean, scale = float(np.mean(t[fi])), float(np.std(t[fi]))
    xf = torch.from_numpy(zf).to(device)
    yf = torch.from_numpy(((t[fi] - mean) / scale).astype(np.float32)).to(device)
    xv = torch.from_numpy(zv).to(device)
    yv = torch.from_numpy(((t[vi] - mean) / scale).astype(np.float32)).to(device)
    n = len(xf)
    nets, epochs = [], []
    for seed in seeds:
        set_seed(seed + split_seed)
        net = FourierResidualMLP(Z.shape[1], width=96, dropout=0.02).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=12,
                                                           min_lr=2.0e-5)
        loss_fn = nn.SmoothL1Loss(beta=0.20)
        gen = torch.Generator().manual_seed(seed + split_seed)
        best, best_state, best_epoch, stale = math.inf, None, 0, 0
        for epoch in range(1, max_epochs + 1):
            net.train()
            order = torch.randperm(n, generator=gen).to(device)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                opt.zero_grad(set_to_none=True)
                loss_fn(net(xf[idx]), yf[idx]).backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                vl = float(torch.mean((net(xv) - yv) ** 2).item())
            sched.step(vl)
            if vl < best - 1.0e-7:
                best, best_epoch, stale = vl, epoch, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                stale += 1
            if stale >= patience:
                break
        net.load_state_dict(best_state)
        net.eval()
        nets.append(net)
        epochs.append(best_epoch)
    return NN(scaler, mean, scale, nets, device, epochs)


@dataclass
class PhysicsResidualModel:
    spec: Spec
    ratios: pd.DataFrame
    tree: object
    nn: NN | None = None
    tree_weight: float = 1.0
    cv: dict = field(default_factory=dict)

    def components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        R = lookup_ratio(X, self.ratios)
        Z, naive = design(X, R, self.spec.extras)
        m = X[:, 3]
        p_tree = TARGETS[self.spec.et_target].decode(self.tree.predict(Z), m, naive)
        p_nn = None
        if self.nn is not None:
            p_nn = TARGETS[self.spec.nn_target].decode(self.nn.predict(Z), m, naive)
        return p_tree, p_nn

    def predict(self, X: np.ndarray) -> np.ndarray:
        p_tree, p_nn = self.components(X)
        if p_nn is None:
            return p_tree.clip(*OD_RANGE)
        w = self.tree_weight
        return (w * p_tree + (1.0 - w) * p_nn).clip(*OD_RANGE)


def _arrays(frame: pd.DataFrame, ratios: pd.DataFrame, spec: Spec):
    X = frame[FEATURES].to_numpy(dtype=float)
    y = frame[TARGET].to_numpy(dtype=float)
    R = lookup_ratio(X, ratios)
    Z, naive = design(X, R, spec.extras)
    return X, y, Z, naive


def fit_et_candidate(train: pd.DataFrame, ratios: pd.DataFrame, spec: Spec, seed: int = SEED,
                     n_estimators: int = 350, n_splits: int = 5, cv: bool = True) -> PhysicsResidualModel:
    """ET candidate on all of ``train``; cv=False skips the internal grouped CV (model.cv is then empty)."""
    X, y, Z, naive = _arrays(train, ratios, spec)
    tgt = TARGETS[spec.et_target]
    t = tgt.encode(y, X[:, 3], naive)
    fold_rmse = []
    for k, (tr, va) in enumerate(cv_folds(train, n_splits=n_splits, seed=seed) if cv else [], start=1):
        et = _fit_et(Z[tr], t[tr], seed + k, n_estimators)
        p = tgt.decode(et.predict(Z[va]), X[va, 3], naive[va]).clip(*OD_RANGE)
        fold_rmse.append(metrics(y[va], p)["rmse"])
    model = PhysicsResidualModel(spec, ratios, _fit_et(Z, t, seed, n_estimators))
    model.cv = {"fold_rmse": fold_rmse, "cv_rmse_mean": float(np.mean(fold_rmse))} if cv else {}
    return model


def fit_hybrid_candidate(train: pd.DataFrame, ratios: pd.DataFrame, spec: Spec, seed: int = SEED,
                         n_splits: int = 5, ensemble_size: int = 3, max_epochs: int = 450,
                         patience: int = 45, tree_estimators: int = 350, device: str | None = None,
                         log=log) -> PhysicsResidualModel:
    """fit_hybrid's recipe (same seeds, folds, blend) with the spec's targets and features."""
    import torch

    from training.hybrid import optimal_blend_weight

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(seed + i for i in range(ensemble_size))
    X, y, Z, naive = _arrays(train, ratios, spec)
    m = X[:, 3]
    te, tn = TARGETS[spec.et_target], TARGETS[spec.nn_target]
    t_et, t_nn = te.encode(y, m, naive), tn.encode(y, m, naive)
    folds = cv_folds(train, n_splits=n_splits, seed=seed)
    oof_t, oof_n = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k, (tr, va) in enumerate(folds, start=1):
        ftrain = train.iloc[tr].reset_index(drop=True)
        et = _fit_et(Z[tr], t_et[tr], seed + k, tree_estimators)
        oof_t[va] = te.decode(et.predict(Z[va]), m[va], naive[va])
        net = _fit_nn(ftrain, Z[tr], t_nn[tr], seeds, seed + 100 * k, device, max_epochs, patience)
        oof_n[va] = tn.decode(net.predict(Z[va]), m[va], naive[va])
        log(f"  {spec.name} fold {k}/{n_splits}: best epochs {net.best_epochs}")
    w = optimal_blend_weight(y, oof_t, oof_n)
    fold_rmse, fold_w = [], []
    for _, va in folds:
        mask = np.ones(len(y), bool)
        mask[va] = False
        wk = optimal_blend_weight(y[mask], oof_t[mask], oof_n[mask])
        fold_w.append(wk)
        fold_rmse.append(metrics(y[va], (wk * oof_t[va] + (1 - wk) * oof_n[va]).clip(*OD_RANGE))["rmse"])
    tree = _fit_et(Z, t_et, seed, tree_estimators)
    net = _fit_nn(train, Z, t_nn, seeds, seed + 999, device, max_epochs, patience)
    log(f"  {spec.name} final: best epochs {net.best_epochs}; tree weight {w:.4f}")
    model = PhysicsResidualModel(spec, ratios, tree, net, w)
    model.cv = {"fold_rmse": fold_rmse, "cv_rmse_mean": float(np.mean(fold_rmse)),
                "cross_fitted_tree_weights": fold_w, "final_best_epochs": net.best_epochs,
                "device": device}
    return model


# ---------------------------------------------------------------- evaluation
def _block(y, p) -> dict:
    out = {"rows": int(len(y))}
    if len(y) >= 2:
        r = metrics(y, p)
        out.update({k: r[k] for k in ("rmse", "mae", "bias", "p95_abs_error")})
    return out


def gap_conditions(test: pd.DataFrame) -> set[tuple]:
    """Holdout conditions with an adjacent-diameter neighbour (same angle, F) also in the holdout."""
    held = set(map(tuple, test[COND].drop_duplicates().to_numpy(float)))
    grid = list(DIAMETER_GRID)
    out = set()
    for ha, fs, d in held:
        i = int(np.argmin(np.abs(np.asarray(grid) - d)))
        for j in (i - 1, i + 1):
            if 0 <= j < len(grid) and (ha, fs, grid[j]) in held:
                out.add((ha, fs, d))
    return out


def evaluate(predict, test: pd.DataFrame, support: pd.DataFrame | None, monotonic: bool = True) -> dict:
    X = test[FEATURES].to_numpy(dtype=float)
    y = test[TARGET].to_numpy(dtype=float)
    p = np.asarray(predict(X), dtype=float)
    ha, d = X[:, 0], X[:, 2]
    res = {"overall": _block(y, p), "tau_bins": {}, "half_angle_tau_le2": {}, "diameter_tau_le2": {},
           "problem_conditions_tau_1_2": {}}
    for name, (lo, hi) in {"le2": (-np.inf, 2.0), "2_4": (2.0, 4.0), "4_8": (4.0, np.inf),
                           "0_1": (-np.inf, 1.0), "1_2": (1.0, 2.0)}.items():
        mk = (y > lo) & (y <= hi)
        res["tau_bins"][name] = _block(y[mk], p[mk])
    for a in sorted(np.unique(ha)):
        mk = (ha == a) & (y <= 2.0)
        res["half_angle_tau_le2"][f"{a:g}"] = _block(y[mk], p[mk])
    for dd in sorted(np.unique(d)):
        mk = np.isclose(d, dd) & (y <= 2.0)
        res["diameter_tau_le2"][f"{dd:g}"] = _block(y[mk], p[mk])
    key = np.round(X[:, :3], 6)
    for c in PROBLEM_CONDITIONS:
        mk = np.all(np.isclose(key, c), axis=1) & (y >= 1.0) & (y <= 2.0)
        res["problem_conditions_tau_1_2"][f"HA{c[0]:g}_F{c[1]:g}_D{c[2]:g}"] = {
            **_block(y[mk], p[mk]), "max_abs": float(np.max(np.abs(p[mk] - y[mk]))) if mk.any() else None}
    pc = np.zeros(len(y), bool)
    for c in PROBLEM_CONDITIONS:
        pc |= np.all(np.isclose(key, c), axis=1) & (y >= 1.0) & (y <= 2.0)
    res["problem_conditions_tau_1_2"]["all3"] = _block(y[pc], p[pc])
    gaps = gap_conditions(test)
    g = np.array([tuple(r) in gaps for r in key])
    res["diameter_gap_conditions"] = {"conditions": len(gaps), "all": _block(y[g], p[g]),
                                      "tau_le2": _block(y[g & (y <= 2)], p[g & (y <= 2)]),
                                      "others_all": _block(y[~g], p[~g])}
    if monotonic and support is not None:
        from training.lut_eval import monotonic_breakdown

        conds = test[COND].drop_duplicates().to_numpy(float)
        res["monotonic"] = monotonic_breakdown(predict, conds, OD_GRID, support)
    return res


# ---------------------------------------------------------------- main
def _short(r: dict) -> str:
    tb, h = r["tau_bins"], r["half_angle_tau_le2"]
    mono = r.get("monotonic", {}).get("0", {}).get("in_support")
    return (f"RMSE {r['overall']['rmse']:.4f} MAE {r['overall']['mae']:.4f} | le2 {tb['le2']['rmse']:.4f} "
            f"2-4 {tb['2_4']['rmse']:.4f} 4-8 {tb['4_8']['rmse']:.4f} | HA0le2 {h['0']['rmse']:.4f} "
            f"prob3 {r['problem_conditions_tau_1_2']['all3']['rmse']:.4f} "
            f"gap {r['diameter_gap_conditions']['all']['rmse']:.4f} | mono_in {mono}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--et-only", action="store_true")
    ap.add_argument("--hybrids", nargs="*", default=None,
                    help="specs to fit as hybrids (default: A_baseline + 2 best non-A by ET CV RMSE)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    from training.lut import support_table

    df = load_dataset()
    train, test = split_conditions(df)
    ratios = load_ratios()
    sup = support_table(test)
    log(f"train {len(train)} / test {len(test)} rows; ratios {len(ratios)} conditions")
    res: dict = {"note": ("Post hoc: all holdout scores use the V1 holdout that already selected the "
                          "shipped model. Hybrid candidates were chosen by grouped 5-fold CV on V1 train."),
                 "settings": {"seed": SEED, "c_mult": C_MULT, "illumination": "pyramid_tan",
                              "ratios_csv": str(RATIOS_CSV), "od_grid": "0-8 step 0.05",
                              "problem_conditions": PROBLEM_CONDITIONS,
                              "specs": {k: vars(v) for k, v in SPECS.items()}},
                 "reference": {}, "extra_trees": {}, "hybrid": {}, "timing_s": {}}

    # references: Nunes alone, shipped-recipe LUT on V1 (lut_v1_eval_table.npz)
    nunes = lambda X: (np.asarray(X, float)[:, 3] / lookup_ratio(X, ratios)).clip(*OD_RANGE)
    res["reference"]["nunes_pyramid_tan"] = evaluate(nunes, test, sup)
    log(f"Nunes pyramid_tan: {_short(res['reference']['nunes_pyramid_tan'])}")
    if LUT_NPZ.exists():
        from training.lut import TABLE_AXES, table_predict

        table = np.load(LUT_NPZ)["true_od_support_isotonic_tau001"]
        res["reference"]["sprayod_lut_v1"] = evaluate(lambda X: table_predict(table, TABLE_AXES, X), test, sup)
        log(f"sprayod LUT (V1): {_short(res['reference']['sprayod_lut_v1'])}")
    v1 = json.loads((MAIN_RESULTS / "v1_benchmark.json").read_text(encoding="utf-8"))["models"]
    res["reference"]["v1_benchmark_hybrid_holdout"] = {k: v1["hybrid"]["holdout"][k] for k in ("rmse", "mae")}

    for name, spec in SPECS.items():
        t = time.perf_counter()
        model = fit_et_candidate(train, ratios, spec)
        r = evaluate(model.predict, test, sup)
        r["cv"] = model.cv
        res["extra_trees"][name] = r
        res["timing_s"][f"et_{name}"] = time.perf_counter() - t
        log(f"ET {name:<17} CV {model.cv['cv_rmse_mean']:.4f} | {_short(r)}")

    if not args.et_only:
        ranked = sorted((k for k in SPECS if not k.startswith("A")),
                        key=lambda k: res["extra_trees"][k]["cv"]["cv_rmse_mean"])
        hybrids = args.hybrids if args.hybrids is not None else ["A_baseline", *ranked[:2]]
        res["settings"]["hybrid_selection_by_et_cv"] = ranked
        for name in hybrids:
            t = time.perf_counter()
            log(f"hybrid {name} ...")
            model = fit_hybrid_candidate(train, ratios, SPECS[name], device=args.device)
            r = evaluate(model.predict, test, sup)
            pt, pn = model.components(test[FEATURES].to_numpy(float))
            y = test[TARGET].to_numpy(float)
            r["components_holdout_rmse"] = {"tree": metrics(y, pt.clip(*OD_RANGE))["rmse"],
                                            "neural": metrics(y, pn.clip(*OD_RANGE))["rmse"]}
            r["tree_weight"] = model.tree_weight
            r["cv"] = model.cv
            res["hybrid"][name] = r
            res["timing_s"][f"hybrid_{name}"] = time.perf_counter() - t
            log(f"HY {name:<17} CV {model.cv['cv_rmse_mean']:.4f} w {model.tree_weight:.3f} | {_short(r)}")
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    res["timing_s"]["total"] = time.perf_counter() - t0
    res["software"] = {"python": platform.python_version(), "numpy": np.__version__}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"wrote {OUT} ({res['timing_s']['total']:.0f} s)")


if __name__ == "__main__":
    main()
