"""A2 production MLP residual model (engine "a2_mlp"): train, cross-validate, export.

    python -m training.a2.mlp --cv [--seeds 1]        grouped-CV sanity check (spike D numbers)
    python -m training.a2.mlp --out DIR               fit on all rows, write mlp.npz + model_card.json

Model (spec 2026-11-20 addendum section 2): tau_true = tau_meas / R + r, where r is the mean of a
5-member MLP ensemble (3 x 128, SiLU). Recipe = spike "MLP_a" (training/experiments/smooth_spike.py,
spike D): inputs and training settings below are copied from it unchanged, so the CV numbers
reproduce (off-grid grouped-CV OOF RMSE 0.1705 +- 0.005 over split seeds 1-3; seed 1 0.1677).

Training frame: training.a2.refit.merged(include_selection=True) = training CSV + V2 (1 mm ROI) + V2b
+ AL (16 192 rows, 960 conditions). R per row: refit.ratios_for_frame (cached Nunes R). V2c and G
data are never read. The final fit uses all rows; as in the spike, 1/7 of the conditions
(inner_split, seed SEED) are held out for early stopping of each member.

Export (numpy only at run time, sprayod.mlp_runtime.MlpResidual): mlp.npz holds the ensemble
weights W{i} (E, in, out) and b{i} (E, 1, out) as float32 (the trained values), the target scaling
mu / sd, the input constants ld0 / ld1 and the tau axis (training.lut.TABLE_AXES_S1["tau_meas"],
-0.2..8, step 0.02, 411 points). The card starts from the A1 base card and keeps support,
feature_ranges, the trusted ceiling (tau_meas <= 1), R method and origin rule. trusted_range_source cites
V2d (the shipped model's hold-out); support / feature_ranges / data_sha256 describe the CSV grid only
(support_source).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from training.a2.export_s1 import A1_BASE_CARD
from training.a2.refit import cv_splits, merged, ratios_for_frame
from training.data import FEATURES, SEED, TARGET, _condition_ids
from training.experiments.physics_residual import COND, OD_RANGE, lookup_ratio
from training.lut import TABLE_AXES_S1

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "training" / "results" / "a2"
CV_JSON = RES / "mlp_cv.json"
DEFAULT_OUT = RES / "mlp_models"
ENGINE = "a2_mlp"

LD0, LD1 = math.log(2.5), math.log(21.5)
MLP_CFG = {"variant": "MLP_a", "width": 128, "depth": 3}
MLP_TRAIN = {"ensemble": 5, "act": "SiLU", "opt": "AdamW", "lr": 3e-3, "weight_decay": 1e-4, "batch": 1024,
             "max_epochs": 1500, "patience": 150, "schedule": "cosine to 2% over max_epochs", "loss": "(weighted) MSE",
             "inner_val": "1/7 of training-fold conditions (StratifiedGroupKFold on angle/5 deg), early stop per member"}
INPUT_DOC = "HA/30, (N_eq-1)/7, (ln d - ln 2.5)/(ln 21.5 - ln 2.5), tau_meas/8, R, (tau_meas/R)/8; target / std"
TARGET_DOC = "r = tau_true - tau_meas / R; trained on (r - mu) / sd, mu / sd of the early-stop training part"


def log(m: str) -> None:
    print(m, flush=True)


def mlp_inputs(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Model inputs (float32, as in training); X columns = FEATURES (HA, N_eq, d, tau_meas)."""
    return np.column_stack([X[:, 0] / 30.0, (X[:, 1] - 1.0) / 7.0, (np.log(X[:, 2]) - LD0) / (LD1 - LD0),
                            X[:, 3] / 8.0, R, X[:, 3] / R / 8.0]).astype(np.float32)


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

    @classmethod
    def from_arrays(cls, W, b, device="cpu"):
        import torch

        net = cls.__new__(cls)
        net.W = [torch.as_tensor(np.asarray(w, np.float32), device=device) for w in W]
        net.b = [torch.as_tensor(np.asarray(v, np.float32), device=device) for v in b]
        net.E = int(net.W[0].shape[0])
        return net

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


class FitResult:
    def __init__(self, net, mu, sd, best_epochs, device):
        self.net, self.mu, self.sd, self.best_epochs, self.device = net, mu, sd, best_epochs, device

    def predict_resid(self, Zin: np.ndarray) -> np.ndarray:
        """Ensemble-mean residual r for model inputs Zin (torch, float32 forward)."""
        import torch

        out = []
        with torch.no_grad():
            for s in range(0, len(Zin), 50_000):
                x = torch.from_numpy(np.ascontiguousarray(Zin[s:s + 50_000], dtype=np.float32)).to(self.device)
                out.append(self.net(x).mean(0).cpu().numpy().astype(float))
        return np.concatenate(out) * self.sd + self.mu

    def predict_tau(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        return X[:, 3] / R + self.predict_resid(mlp_inputs(X, R))

    def arrays(self) -> dict:
        W = [w.detach().cpu().numpy().astype(np.float32) for w in self.net.W]
        b = [v.detach().cpu().numpy().astype(np.float32) for v in self.net.b]
        return {"W": W, "b": b, "mu": self.mu, "sd": self.sd}


def fit_mlp(frame: pd.DataFrame, Zin: np.ndarray, t: np.ndarray, w: np.ndarray, seed: int, device: str,
            cfg: dict = MLP_CFG, max_epochs: int | None = None) -> FitResult:
    """Spike-D MLP_a training (smooth_spike.fit_mlp, unchanged apart from the return value).

    ``max_epochs`` overrides MLP_TRAIN["max_epochs"] (tests only); the cosine schedule follows it.
    """
    import torch

    fi, vi = inner_split(frame, seed)
    mu, sd = float(np.mean(t[fi])), float(np.std(t[fi]))
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    xf, yf, wf = T(Zin[fi]), T((t[fi] - mu) / sd), T(w[fi] / w[fi].mean())
    xv, yv, wv = T(Zin[vi]), T((t[vi] - mu) / sd), T(w[vi] / w[vi].mean())
    E = MLP_TRAIN["ensemble"]
    net = EnsMLP(Zin.shape[1], cfg["width"], cfg["depth"], E, seed, device)
    opt = torch.optim.AdamW(net.params(), lr=MLP_TRAIN["lr"], weight_decay=MLP_TRAIN["weight_decay"])
    n_ep = MLP_TRAIN["max_epochs"] if max_epochs is None else int(max_epochs)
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
    return FitResult(net, mu, sd, best_ep.tolist(), device)


def fit_frame(frame: pd.DataFrame, ratios: pd.DataFrame, seed: int, device: str,
              max_epochs: int | None = None) -> FitResult:
    """MLP_a on all rows of ``frame`` (equal row weights, offgrid_weight 1.0)."""
    X = frame[FEATURES].to_numpy(float)
    y = frame[TARGET].to_numpy(float)
    R = lookup_ratio(X, ratios)
    t = y - X[:, 3] / R
    return fit_mlp(frame, mlp_inputs(X, R), t, np.ones(len(y)), seed, device, max_epochs=max_epochs)


# ------------------------------------------------------------------ export
def write_npz(fit: FitResult, path: Path, tau_axis: np.ndarray = TABLE_AXES_S1["tau_meas"]) -> str:
    """Write mlp.npz atomically; returns its sha256."""
    a = fit.arrays()
    arrays = {f"W{i}": w for i, w in enumerate(a["W"])}
    arrays.update({f"b{i}": v for i, v in enumerate(a["b"])})
    arrays.update({"mu": np.float64(a["mu"]), "sd": np.float64(a["sd"]), "ld0": np.float64(LD0),
                   "ld1": np.float64(LD1), "tau_axis": np.asarray(tau_axis, np.float64),
                   "n_layers": np.int64(len(a["W"]))})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _software() -> dict:
    import sklearn
    import torch

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "torch (training only)": torch.__version__}


# V2d (docs/results/2026-11-20-v2d-sota.md) is the hold-out of the shipped a2_mlp model (plan T13 step 2:
# "card trusted range from V2d bins, documented as V2d"). The flag ceiling tau_meas <= 1 is where the error rises
# (2026-12-15: the fixed-threshold wording was removed). The tau_meas-bin RMSE values come from the saved V2d
# predictions (docs/paper/figures/data/fig_sec23.npz); V2d was not re-scored.
V2D_TRUSTED_RANGE = (
    "V2d (training/v2d/protocol.json, protocol commit 2759bdc; shipped a2_mlp model d954f90; 48 fresh simulation "
    "runs, 384 points, 1 mm ROI; docs/results/2026-11-20-v2d-sota.md): the flag ceiling is tau_meas <= 1 (tau_meas-bin RMSE "
    "0-1 0.082, 1-2 0.199 from the saved predictions, not a re-score: the error rises above it). a2_mlp RMSE by true-OD "
    "bin 0-1 0.047, 1-2 0.059, 2-4 0.073, 4-6 0.190, 6-8 0.216; overall RMSE 0.160 (60 % ROI 0.134), the lowest of "
    "the 5 methods, but the verdict is not SOTA under the frozen paired-bootstrap rule (95 % CI includes 0). "
    "Earlier, for other models:")
SUPPORT_SOURCE = ("support, feature_ranges and data_sha256 describe the training CSV grid only (840 conditions); "
                  "they do not cover the V2, V2b or AL rows that are also in the training frame")


V2E_TRUSTED_RANGE = (
    "V2e (training/v2e/protocol.json, protocol commit 554f6ab; ID 470-corrected a2_mlp, --csv-fixes; 48 fresh "
    "simulation runs, sims 2803-2850, 384 points, 1 mm ROI; training/results/v2e/v2e_eval.json, commit 198a6cd): "
    "the flag ceiling is "
    "tau_meas <= 1 (bin RMSE 0-1 0.072, 1-2 0.182: the error rises above it). Overall RMSE 0.1475 against 0.1490 for the model it replaces; "
    "paired condition-bootstrap 95 % CI of the difference [-0.0039, +0.0007]: shipped by the protocol rule, "
    "no claim of better. Earlier, for the model it replaces:")
REPLACES_MODEL = {
    "engine": "a2_mlp", "model_sha256": "73b91862fff40e5ce2240679a9d4bdb18e0e429dba3c2abbddff6170f0764823",
    "card_sha256": "e38b5bded8648cde7f3aefd6e502cbbc869d77de667e1e2c69ad293ce8643224", "git": "d954f90",
    "reason": "trained with the ID 470 data error (8 tau_meas values about half the true value)"}


def trusted_range_source(base_text: str, csv_fixes: bool = False) -> str:
    """V2d text (with csv_fixes: V2e text + V2d text) + the base card text (the base text has no final period)."""
    base_text = base_text.strip()
    if not base_text.endswith("."):
        base_text += "."
    head = f"{V2E_TRUSTED_RANGE} {V2D_TRUSTED_RANGE}" if csv_fixes else V2D_TRUSTED_RANGE
    return f"{head} {base_text}"


_TABLE_KEYS = ("et", "table", "table_axes_shape", "table_axis_sizes", "table_axes", "tau_step")


def mlp_card(base: dict, base_sha256: str, model_sha256: str, fit: FitResult, n_rows: int, n_conditions: int,
             sources: dict, seed: int, tau_axis: np.ndarray, cv: dict | None) -> dict:
    """a2_mlp card: base card minus the table fields, plus engine / model / training / recipe fields."""
    card = {k: v for k, v in base.items() if k not in _TABLE_KEYS}
    tau = np.asarray(tau_axis, float)
    card.update({
        "engine": ENGINE,
        "model_file": "mlp.npz",
        "model_sha256": model_sha256,
        "trusted_range_source": trusted_range_source(base["trusted_range_source"]),
        "support_source": SUPPORT_SOURCE,
        "tau_axis": {"min": float(tau[0]), "max": float(tau[-1]), "step": float(np.round(tau[1] - tau[0], 6)),
                     "n": int(tau.size), "source": "mlp.npz key tau_axis (training.lut.TABLE_AXES_S1['tau_meas'])"},
        "mlp": {**MLP_CFG, "ensemble": MLP_TRAIN["ensemble"], "activation": "SiLU", "inputs": INPUT_DOC,
                "target": TARGET_DOC, "train": MLP_TRAIN, "seed": seed, "best_epochs": fit.best_epochs,
                "mu": fit.mu, "sd": fit.sd, "device": fit.device,
                "recipe": "spike D MLP_a (training/experiments/smooth_spike.py); training.a2.mlp --out",
                "runtime": "sprayod.mlp_runtime.MlpResidual (numpy float64 forward of the float32 weights); "
                           "curve = a1.assemble_curve(tau_axis, r, R)"},
        "previous_model": {"engine": base["engine"], "card_sha256": base_sha256,
                           "model_sha256": base.get("model_sha256_lut"), "table": base.get("table"),
                           "training_rows": base.get("training_rows"),
                           "location": "tests/data/a1_model (= git ac565e1 src/sprayod/models)"},
        "previous_card_sha256": base_sha256,
        "training": {"rows": n_rows, "seed": seed, "conditions": n_conditions, "sources": sources,
                     "frame": "training.a2.refit.merged(include_selection=True): training CSV + V2 (1 mm ROI) + "
                              "V2b + 144 AL runs; V2c and G data not used"},
        "training_rows": n_rows,
        "al_batches": 3,
        "include_selection": True,
        "software": _software(),
    })
    card.pop("model_sha256_lut", None)
    if cv is not None:
        card["cv_sanity"] = cv
    return card


def export(out: Path, seed: int = SEED, device: str | None = None, base_card: Path = A1_BASE_CARD,
           cv_json: Path = CV_JSON, csv_fixes: bool = False) -> dict:
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    frame, source = merged(include_selection=True, csv_fixes=csv_fixes)
    frame = frame.reset_index(drop=True)
    ratios = ratios_for_frame(frame)
    t0 = time.perf_counter()
    log(f"fitting {MLP_CFG['variant']} on {len(frame)} rows (seed {seed}, {device}) ...")
    fit = fit_frame(frame, ratios, seed, device)
    log(f"best epochs {fit.best_epochs}; {time.perf_counter() - t0:.0f} s")
    out = Path(out)
    tau_axis = TABLE_AXES_S1["tau_meas"]
    sha = write_npz(fit, out / "mlp.npz", tau_axis)
    base_bytes = Path(base_card).read_bytes()
    base = json.loads(base_bytes.decode("utf-8"))
    if base.get("engine") != "a1_resid_nunes":
        raise RuntimeError(f"base card engine {base.get('engine')!r} is not a1_resid_nunes")
    lut = Path(base_card).with_name("lut.npz")
    base["model_sha256_lut"] = hashlib.sha256(lut.read_bytes()).hexdigest() if lut.exists() else None
    cv = None
    if Path(cv_json).exists():
        cv = json.loads(Path(cv_json).read_text(encoding="utf-8"))
    card = mlp_card(base, hashlib.sha256(base_bytes).hexdigest(), sha, fit, len(frame),
                    int(frame[COND].drop_duplicates().shape[0]), pd.Series(source).value_counts().to_dict(),
                    seed, tau_axis, cv)
    if csv_fixes:
        card["csv_fixes"] = ("ID 470 (HA 0 / N 5.0 / d 15.81 um / Range1): 8 tau_meas values replaced by the 1 mm ROI "
                             "re-extraction of sim 470 (training/results/check_20261204/runs.json, cond F470)")
        card["trusted_range_source"] = trusted_range_source(base["trusted_range_source"], csv_fixes=True)
        card["replaces_model"] = REPLACES_MODEL
    tmp = out / "model_card.tmp.json"
    tmp.write_text(json.dumps(card, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, out / "model_card.json")
    log(f"mlp.npz {(out / 'mlp.npz').stat().st_size} bytes, sha256 {sha}; card written to {out}")
    return card


# ------------------------------------------------------------------ CV sanity check
def _rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def run_cv(seeds=(1,), device: str | None = None, out: Path = CV_JSON) -> dict:
    """Spike-D grouped CV (refit.cv_splits, 5 folds, fit seed = split seed + k), OOF RMSE clipped to [0, 8].

    "raw": row predictions tau/R + r (as the spike). "assembled": the shipped runtime path, r on the
    tau axis per validation condition, a1.assemble_curve, np.interp at the row's tau_meas.
    """
    import torch

    from sprayod.a1 import assemble_curve

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    frame, source = merged(include_selection=True)
    frame = frame.reset_index(drop=True)
    source = np.asarray(source)
    ratios = ratios_for_frame(frame)
    X = frame[FEATURES].to_numpy(float)
    y = frame[TARGET].to_numpy(float)
    R = lookup_ratio(X, ratios)
    axis = np.asarray(TABLE_AXES_S1["tau_meas"], float)
    off = source != "csv"
    doc = {"rows": len(frame), "sources": pd.Series(source).value_counts().to_dict(), "device": device,
           "folds": "refit.cv_splits(frame, 5, seed); fit seed = split seed + k", "per_seed": {}}
    for seed in seeds:
        t0 = time.perf_counter()
        raw = np.empty(len(frame))
        asm = np.empty(len(frame))
        epochs = []
        for k, (tr, va) in enumerate(cv_splits(frame, 5, seed), start=1):
            fit = fit_frame(frame.iloc[tr].reset_index(drop=True), ratios, seed + k, device)
            epochs.append(fit.best_epochs)
            raw[va] = np.clip(fit.predict_tau(X[va], R[va]), *OD_RANGE)
            conds, inv = np.unique(np.round(X[va, :3], 6), axis=0, return_inverse=True)
            inv = np.asarray(inv).ravel()
            for c in range(len(conds)):
                sel = va[inv == c]
                Rc = R[sel[0]]
                Xq = np.column_stack([np.repeat(X[sel[:1], :3], axis.size, axis=0), axis])
                curve = assemble_curve(axis, fit.predict_resid(mlp_inputs(Xq, np.full(axis.size, Rc))), Rc)
                asm[sel] = np.interp(X[sel, 3], axis, curve)
            torch.cuda.empty_cache()
        res = {}
        for name, p in (("raw", raw), ("assembled", asm)):
            e = p - y
            res[name] = {"overall": _rmse(e), "csv": _rmse(e[~off]), "offgrid": _rmse(e[off])}
        res["best_epochs"] = epochs
        res["seconds"] = time.perf_counter() - t0
        doc["per_seed"][str(seed)] = res
        log(f"seed {seed}: raw overall {res['raw']['overall']:.4f} csv {res['raw']['csv']:.4f} "
            f"offgrid {res['raw']['offgrid']:.4f} | assembled offgrid {res['assembled']['offgrid']:.4f} "
            f"({res['seconds']:.0f} s)")
    doc["spike_reference"] = {"offgrid_mean_seeds_1_3": 0.1705, "offgrid_sd": 0.0047, "offgrid_seed_1": 0.1677,
                              "source": "training/results/experiments/spike_d.json cv.models.MLP_a"}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    log(f"wrote {out}")
    return doc


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.mlp")
    ap.add_argument("--out", type=Path, default=None, help=f"export folder (default {DEFAULT_OUT})")
    ap.add_argument("--cv", action="store_true", help=f"grouped-CV sanity check only (writes {CV_JSON.name})")
    ap.add_argument("--seeds", nargs="*", type=int, default=[1], help="CV split seeds (default 1)")
    ap.add_argument("--seed", type=int, default=SEED, help="final-fit seed")
    ap.add_argument("--device", default=None)
    ap.add_argument("--csv-fixes", action="store_true", help="apply merge.apply_csv_fixes (ID 470, 2026-12-04)")
    a = ap.parse_args(argv)
    if a.cv:
        run_cv(a.seeds, a.device)
        return
    export(a.out or DEFAULT_OUT, a.seed, a.device, csv_fixes=a.csv_fixes)


if __name__ == "__main__":
    main()
