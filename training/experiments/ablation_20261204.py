"""Ablation and data-error check for the a2_mlp residual model (2026-12-04, after an external review).

    python -m training.experiments.ablation_20261204 [--seeds 1 2 3] [--frac-seeds 1 2]

Training frame: training.a2.refit.merged(include_selection=True) (CSV + V2 + V2b + AL, 16 192 rows).
V2c, V2d and G data are never read (merge guard). Grouped 5-fold CV (refit.cv_splits), fit seed =
split seed + k, recipe training.a2.mlp.fit_mlp unchanged.

Variants (all scored on the same out-of-fold rows; the 8 rows of run ID 470 are never scored):
  phys_mlp       tau_meas/R + MLP residual, the shipped recipe, ID 470 in training
  phys_mlp_fix   as phys_mlp, ID 470 removed from training
  pure_mlp       same MLP, target tau_true, inputs HA, N, ln d, tau_meas only (no R), ID 470 removed
  pure_mlp_R     same MLP, target tau_true, the six shipped inputs (with R), ID 470 removed
Data-size curve: phys_mlp_fix and pure_mlp trained on 5/10/25/50 % of the training-fold conditions.

ID 470 = training CSV run HA 0 / N 5.0 / d 15.81 um / Range1 (tau_true 0.5-4); its tau_meas is about
half of its N-neighbours (docs/v4_nunes_report.md section 4.4). Output: training/results/experiments/
ablation_20261204.json. Scores are raw predictions clipped to [0, 8] (the run-time curve rules are not
applied; mlp_cv.json shows they change the CV RMSE by < 1e-4).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from training.a2.mlp import LD0, LD1, fit_mlp, mlp_inputs
from training.a2.refit import cv_splits, merged, ratios_for_frame
from training.data import FEATURES, TARGET, _condition_ids
from training.experiments.physics_residual import OD_RANGE, lookup_ratio

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "results" / "experiments" / "ablation_20261204.json"
FRACTIONS = (0.05, 0.10, 0.25, 0.50)


def id470_mask(frame, source) -> np.ndarray:
    X = frame[FEATURES].to_numpy(float)
    t = frame[TARGET].to_numpy(float)
    return ((np.asarray(source) == "csv") & (X[:, 0] == 0) & (X[:, 1] == 5.0)
            & np.isclose(X[:, 2], 15.81, atol=0.01) & (t >= 0.5) & (t <= 4.0))


def pure_inputs(X: np.ndarray) -> np.ndarray:
    return np.column_stack([X[:, 0] / 30.0, (X[:, 1] - 1.0) / 7.0, (np.log(X[:, 2]) - LD0) / (LD1 - LD0),
                            X[:, 3] / 8.0]).astype(np.float32)


def fit_predict(variant: str, frame, X, y, R, tr, va, seed, device):
    sub = frame.iloc[tr].reset_index(drop=True)
    w = np.ones(len(tr))
    if variant.startswith("phys"):
        fit = fit_mlp(sub, mlp_inputs(X[tr], R[tr]), y[tr] - X[tr, 3] / R[tr], w, seed, device)
        p = X[va, 3] / R[va] + fit.predict_resid(mlp_inputs(X[va], R[va]))
    elif variant == "pure_mlp":
        fit = fit_mlp(sub, pure_inputs(X[tr]), y[tr], w, seed, device)
        p = fit.predict_resid(pure_inputs(X[va]))
    elif variant == "pure_mlp_R":
        fit = fit_mlp(sub, mlp_inputs(X[tr], R[tr]), y[tr], w, seed, device)
        p = fit.predict_resid(mlp_inputs(X[va], R[va]))
    else:
        raise ValueError(variant)
    return np.clip(p, *OD_RANGE)


def rmse(e) -> float:
    return float(math.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def scores(pred, y, X, source, score) -> dict:
    e = pred - y
    off = np.asarray(source) != "csv"
    out = {"overall": rmse(e[score]), "csv": rmse(e[score & ~off]), "offgrid": rmse(e[score & off]),
           "ha_le_2": rmse(e[score & (X[:, 0] <= 2)])}
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8.01)):
        out[f"tau_{lo}-{int(hi)}"] = rmse(e[score & (y >= lo) & (y < hi)])
    return out


def main(argv=None) -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--frac-seeds", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    frame, source = merged(include_selection=True)
    frame = frame.reset_index(drop=True)
    source = np.asarray(source)
    X = frame[FEATURES].to_numpy(float)
    y = frame[TARGET].to_numpy(float)
    R = lookup_ratio(X, ratios_for_frame(frame))
    bad = id470_mask(frame, source)
    assert bad.sum() == 8, bad.sum()
    score = ~bad
    groups = _condition_ids(frame)
    doc = {"rows": len(frame), "id470_rows": int(bad.sum()), "device": device, "main": {}, "fraction": {}}
    t0 = time.perf_counter()
    for variant in ("phys_mlp", "phys_mlp_fix", "pure_mlp", "pure_mlp_R"):
        doc["main"][variant] = {}
        for seed in a.seeds:
            pred = np.full(len(y), np.nan)
            for k, (tr, va) in enumerate(cv_splits(frame, 5, seed), start=1):
                if variant != "phys_mlp":
                    tr = tr[~bad[tr]]
                pred[va] = fit_predict(variant, frame, X, y, R, tr, va, seed + k, device)
            doc["main"][variant][str(seed)] = scores(pred, y, X, source, score)
            print(variant, seed, {k: round(v, 4) for k, v in doc["main"][variant][str(seed)].items()},
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    for variant in ("phys_mlp_fix", "pure_mlp"):
        doc["fraction"][variant] = {}
        for frac in FRACTIONS:
            doc["fraction"][variant][str(frac)] = {}
            for seed in a.frac_seeds:
                pred = np.full(len(y), np.nan)
                rng = np.random.default_rng(1000 * seed + int(frac * 100))
                for k, (tr, va) in enumerate(cv_splits(frame, 5, seed), start=1):
                    tr = tr[~bad[tr]]
                    gs = np.unique(groups[tr])
                    keep = rng.choice(gs, max(8, int(round(frac * len(gs)))), replace=False)
                    tr = tr[np.isin(groups[tr], keep)]
                    pred[va] = fit_predict(variant, frame, X, y, R, tr, va, seed + k, device)
                doc["fraction"][variant][str(frac)][str(seed)] = scores(pred, y, X, source, score)
                print(variant, frac, seed, round(doc["fraction"][variant][str(frac)][str(seed)]["overall"], 4),
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
    doc["seconds"] = time.perf_counter() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
