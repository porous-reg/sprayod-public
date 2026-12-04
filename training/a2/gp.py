"""S2: smooth Gaussian-process model of the A1 residual t = tau_true - tau_meas / R.

Model (exact GP in torch; GPU if available; hyper-parameter fit float32, posterior float64):
  inputs  z = (HA / 30, (N_eq - 1) / 7, (ln d - ln 2.5) / (ln 21.5 - ln 2.5), tau_meas / 8, R)
          (inputs="base", the default; "naive" adds tau_meas / R / 8, "noR" drops R: diagnostics)
  prior   t(z) ~ GP(m(z), k(z, z')),  m(z) = w0 + w . z (linear mean, so extrapolation along
          tau_meas beyond the support follows a plane, not a constant)
          k = s^2 * Matern-5/2 with one length scale per input (ARD) + noise^2 * I
  hyper-parameters (length scales, s, noise, w) maximise the exact marginal likelihood on a
  random subset of N_HYP training rows (Adam, HYP_ITERS steps); the posterior then
  conditions on ALL training rows (one Cholesky of the full kernel matrix).

Why an exact GP and not SVGP / an MLP ensemble: 14,272 rows fit as one 14k x 14k Cholesky on
the GPU in seconds, the posterior mean is smooth in every input (no split thresholds as in
ExtraTrees) and the posterior std is the exact GP std, which grows away from the training
conditions (used by active learning, Tasks 7/8).

R per row: from the ``ratios`` table given to ``fit`` (COND + "R"), else ``sprayod.a1.condition_ratio``
(exact runtime Nunes R; ~1.5 s per new condition, cached). ``predict``/``predict_std`` also take
R directly.

    python -m training.a2.gp [--cv] [--save DIR]

Results 2026-11-18 (training/results/a2/s2_*.json, Task 6 report): grouped 5-fold CV RMSE 0.1005
(ET-C 0.0903), but V2+V2b pooled RMSE 0.2084 (S2 table) vs 0.1568 (shipped S1): the smooth GP
does not generalise better off-grid; S2 is not shipped.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES, SEED, TARGET, cv_folds

COND = FEATURES[:3]
LD0, LD1 = math.log(2.5), math.log(21.5)
N_HYP = 4000
HYP_ITERS = 300
HYP_LR = 0.05
JITTER = 1e-6
HYP_JITTER = 1e-5  # float32 marginal-likelihood fit
PRED_BATCH = 5_000
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAVE = ROOT / "training" / "results" / "a2" / "s2_gp"
CV_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0001))  # on tau_true


INPUT_SETS = ("base", "naive", "noR")
INPUT_DOC = {"base": "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), tau_meas/8, R",
             "naive": "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), tau_meas/8, R, tau_meas/R/8",
             "noR": "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), tau_meas/8 (R only in the target)"}


def scale_inputs(X: np.ndarray, R: np.ndarray, inputs: str = "base") -> np.ndarray:
    """base: (HA, N_eq, ln d, tau_meas, R) scaled to ~[0, 1]; naive: + tau_meas / R / 8."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    R = np.asarray(R, dtype=float)
    cols = [X[:, 0] / 30.0, (X[:, 1] - 1.0) / 7.0, (np.log(X[:, 2]) - LD0) / (LD1 - LD0), X[:, 3] / 8.0, R]
    if inputs == "naive":
        cols.append(X[:, 3] / R / 8.0)
    elif inputs == "noR":
        cols.pop()
    elif inputs != "base":
        raise ValueError(f"inputs must be one of {INPUT_SETS}, got {inputs!r}")
    return np.column_stack(cols)


def _key(c) -> tuple[float, float, float]:
    return tuple(round(float(v), 6) for v in c)


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _matern52(A, B, ls):
    import torch

    d = torch.cdist(A / ls, B / ls)
    s5 = math.sqrt(5.0) * d
    return (1.0 + s5 + s5 * s5 / 3.0) * torch.exp(-s5)


@dataclass
class ResidualGP:
    n_hyp: int = N_HYP
    hyp_iters: int = HYP_ITERS
    seed: int = SEED
    device: str | None = None
    inputs: str = "base"
    # fitted state
    hyp: dict = field(default_factory=dict)  # log_ls (5,), log_s2, log_noise2, w (6,)
    Z: np.ndarray | None = None
    t: np.ndarray | None = None
    ratio_map: dict = field(default_factory=dict)
    fit_seconds: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------ R
    def ratios_for(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        conds, inv = np.unique(np.round(X[:, :3], 6), axis=0, return_inverse=True)
        vals = np.empty(len(conds))
        for i, c in enumerate(conds):
            k = _key(c)
            if k not in self.ratio_map:
                from sprayod.a1 import condition_ratio

                self.ratio_map[k] = float(condition_ratio(*k))
            vals[i] = self.ratio_map[k]
        return vals[inv.ravel()]

    # ------------------------------------------------------------ fit
    def _fit_hyp(self, Z: np.ndarray, t: np.ndarray) -> dict:
        import torch

        dev = _device(self.device)
        HYP_DTYPE = torch.float32  # fp64 backward is ~20x slower on GeForce cards; posterior stays fp64
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(Z))[: self.n_hyp]
        A = torch.tensor(Z[idx], dtype=HYP_DTYPE, device=dev)
        b = torch.tensor(t[idx], dtype=HYP_DTYPE, device=dev)
        H = torch.cat([torch.ones(len(A), 1, dtype=HYP_DTYPE, device=dev), A], 1)
        p = {"log_ls": torch.full((Z.shape[1],), math.log(0.3), dtype=HYP_DTYPE, device=dev),
             "log_s2": torch.tensor(0.0, dtype=HYP_DTYPE, device=dev),
             "log_noise2": torch.tensor(math.log(1e-2), dtype=HYP_DTYPE, device=dev),
             "w": torch.zeros(Z.shape[1] + 1, dtype=HYP_DTYPE, device=dev)}
        for v in p.values():
            v.requires_grad_(True)
        opt = torch.optim.Adam(p.values(), lr=HYP_LR)
        eye = torch.eye(len(A), dtype=HYP_DTYPE, device=dev)
        for _ in range(self.hyp_iters):
            opt.zero_grad()
            K = torch.exp(p["log_s2"]) * _matern52(A, A, torch.exp(p["log_ls"])) \
                + (torch.exp(p["log_noise2"]) + HYP_JITTER) * eye
            r = b - H @ p["w"]
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(r[:, None], L)
            nll = 0.5 * (r[:, None] * a).sum() + torch.log(torch.diagonal(L)).sum()
            (nll / len(A)).backward()
            opt.step()
        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in p.items()}

    def fit(self, df: pd.DataFrame, ratios: pd.DataFrame) -> "ResidualGP":
        t0 = time.perf_counter()
        self.ratio_map = {_key(c): float(v) for c, v in zip(ratios[COND].to_numpy(float), ratios["R"].to_numpy(float))}
        X = df[FEATURES].to_numpy(float)
        R = self.ratios_for(X)
        self.Z = scale_inputs(X, R, self.inputs)
        self.t = df[TARGET].to_numpy(float) - X[:, 3] / R
        self.hyp = self._fit_hyp(self.Z, self.t)
        self._cache = {}
        self._posterior()
        self.fit_seconds = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ posterior
    def _posterior(self) -> dict:
        if self._cache:
            return self._cache
        import torch

        dev = _device(self.device)
        A = torch.tensor(self.Z, dtype=torch.float64, device=dev)
        b = torch.tensor(self.t, dtype=torch.float64, device=dev)
        ls = torch.tensor(np.exp(self.hyp["log_ls"]), dtype=torch.float64, device=dev)
        s2 = float(np.exp(self.hyp["log_s2"]))
        w = torch.tensor(self.hyp["w"], dtype=torch.float64, device=dev)
        K = s2 * _matern52(A, A, ls)
        K.diagonal().add_(float(np.exp(self.hyp["log_noise2"])) + JITTER)
        L = torch.linalg.cholesky(K)
        del K
        m = w[0] + A @ w[1:]
        alpha = torch.cholesky_solve((b - m)[:, None], L)[:, 0]
        self._cache = {"A": A, "L": L, "alpha": alpha, "ls": ls, "s2": s2, "w": w, "dev": dev}
        return self._cache

    def _inputs(self, X, R):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        R = self.ratios_for(X) if R is None else np.broadcast_to(np.asarray(R, dtype=float), (len(X),))
        return scale_inputs(X, R, self.inputs)

    def predict(self, X: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
        """Posterior mean of the residual tau_true - tau_meas / R; X columns = FEATURES."""
        import torch

        c = self._posterior()
        Z = self._inputs(X, R)
        out = np.empty(len(Z))
        with torch.no_grad():
            for s in range(0, len(Z), PRED_BATCH):
                B = torch.tensor(Z[s:s + PRED_BATCH], dtype=torch.float64, device=c["dev"])
                mu = c["w"][0] + B @ c["w"][1:] + c["s2"] * _matern52(B, c["A"], c["ls"]) @ c["alpha"]
                out[s:s + len(B)] = mu.cpu().numpy()
        return out

    def predict_std(self, X: np.ndarray, R: np.ndarray | None = None, noise: bool = False) -> np.ndarray:
        """Posterior std of the latent residual (``noise=True`` adds the fitted noise)."""
        import torch

        c = self._posterior()
        Z = self._inputs(X, R)
        out = np.empty(len(Z))
        nz = float(np.exp(self.hyp["log_noise2"])) if noise else 0.0
        bs = max(1, PRED_BATCH // 10)
        with torch.no_grad():
            for s in range(0, len(Z), bs):
                B = torch.tensor(Z[s:s + bs], dtype=torch.float64, device=c["dev"])
                Ks = c["s2"] * _matern52(c["A"], B, c["ls"])
                v = torch.linalg.solve_triangular(c["L"], Ks, upper=False)
                var = c["s2"] - (v * v).sum(0) + nz
                out[s:s + len(B)] = torch.sqrt(torch.clamp(var, min=1e-12)).cpu().numpy()
        return out

    def predict_tau(self, X: np.ndarray) -> np.ndarray:
        """tau_true = tau_meas / R + residual, raw (no origin rule, isotonic or clip)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        R = self.ratios_for(X)
        return X[:, 3] / R + self.predict(X, R)

    # ------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        """Training inputs, residuals, hyper-parameters and R map (no Cholesky: refactored on load)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.ratio_map.keys()), dtype=float).reshape(-1, 3)
        np.savez_compressed(path / "gp.npz", Z=self.Z, t=self.t, ratio_cond=keys,
                            ratio_R=np.array(list(self.ratio_map.values()), dtype=float),
                            **{f"hyp_{k}": np.asarray(v) for k, v in self.hyp.items()})
        meta = {"n_hyp": self.n_hyp, "hyp_iters": self.hyp_iters, "seed": self.seed,
                "fit_seconds": self.fit_seconds, "kernel": "matern52_ard", "mean": "linear",
                "inputs": self.inputs, "input_scaling": INPUT_DOC[self.inputs], "hyp": self.describe()}
        (path / "gp.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "ResidualGP":
        path = Path(path)
        meta = json.loads((path / "gp.json").read_text(encoding="utf-8"))
        with np.load(path / "gp.npz") as z:
            g = cls(n_hyp=meta["n_hyp"], hyp_iters=meta["hyp_iters"], seed=meta["seed"], device=device,
                    inputs=meta["inputs"])
            g.Z, g.t = z["Z"], z["t"]
            g.hyp = {k[4:]: (z[k] if z[k].ndim else z[k][()]) for k in z.files if k.startswith("hyp_")}
            g.ratio_map = {_key(c): float(r) for c, r in zip(z["ratio_cond"], z["ratio_R"])}
        g.fit_seconds = float(meta.get("fit_seconds", 0.0))
        return g

    def describe(self) -> dict:
        h = self.hyp
        return {"length_scales": [float(v) for v in np.exp(h["log_ls"])],
                "signal_std": float(np.exp(0.5 * h["log_s2"])),
                "noise_std": float(np.exp(0.5 * h["log_noise2"])),
                "mean_w": [float(v) for v in np.asarray(h["w"])]}

    def release(self) -> None:
        """Free the GPU posterior (it is rebuilt on the next predict)."""
        self._cache = {}
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _bin_rmse(y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    for lo, hi in CV_BINS:
        m = (y >= lo) & (y < hi)
        out[f"{lo:g}-{min(hi, 8):g}"] = {"n": int(m.sum()),
                                         "rmse": float(np.sqrt(np.mean((p[m] - y[m]) ** 2))) if m.any() else None}
    return out


def grouped_cv(df: pd.DataFrame, ratios: pd.DataFrame, n_splits: int = 5, seed: int = SEED, **kw) -> dict:
    """Condition-grouped CV (training.data.cv_folds): tau_true = tau_meas / R + residual, clip [0, 8]."""
    y = df[TARGET].to_numpy(float)
    pred = np.empty(len(df))
    t0 = time.perf_counter()
    for k, (tr, va) in enumerate(cv_folds(df, n_splits=n_splits, seed=seed)):
        g = ResidualGP(seed=seed + k, **kw).fit(df.iloc[tr], ratios)
        pred[va] = g.predict_tau(df.iloc[va][FEATURES].to_numpy(float))
        g.release()
        del g
    pred = np.clip(pred, 0.0, 8.0)
    return {"rmse": float(np.sqrt(np.mean((pred - y) ** 2))), "by_bin": _bin_rmse(y, pred),
            "n": int(len(y)), "seconds": time.perf_counter() - t0, "pred": pred}


def main(argv=None) -> None:
    from training.data import load_dataset
    from training.experiments.physics_residual import load_ratios

    ap = argparse.ArgumentParser(prog="python -m training.a2.gp")
    ap.add_argument("--cv", action="store_true", help="grouped 5-fold CV on the training CSV")
    ap.add_argument("--save", type=Path, default=DEFAULT_SAVE, help="fit on all rows and save here")
    ap.add_argument("--cv-out", type=Path, default=ROOT / "training" / "results" / "a2" / "s2_cv.json")
    a = ap.parse_args(argv)
    df, ratios = load_dataset(), load_ratios()
    if a.cv:
        r = grouped_cv(df, ratios)
        r.pop("pred")
        print(json.dumps(r, indent=1))
        a.cv_out.parent.mkdir(parents=True, exist_ok=True)
        a.cv_out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    g = ResidualGP().fit(df, ratios)
    g.save(a.save)
    print(f"fit {g.fit_seconds:.1f} s on {len(df)} rows; {g.describe()}; saved to {a.save}")


if __name__ == "__main__":
    main()
