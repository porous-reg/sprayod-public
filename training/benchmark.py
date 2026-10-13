"""V1 benchmark: LightGBM vs Extra Trees vs hybrid on the 0-30 deg condition split.

Run from the repo root:  python -m training.benchmark
Writes training/results/v1_benchmark.json and prints the engine gate verdict.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import torch

from training.data import DATA_CSV, FEATURES, SEED, TARGET, cv_folds, load_dataset, split_conditions
from training.gate import gate, gate_checks
from training.hybrid import fit_hybrid
from training.metrics import metrics, monotonic_violation_rate, regime_metrics
from training.models import fit_extra_trees, fit_lightgbm, tune_lightgbm

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OD_GRID = np.arange(0, 8.0001, 0.05)
OD_RANGE = (0.0, 8.0)
SPEED_ROWS = 10_000_000
SPEED_REPEATS = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def _summary(name, fold_rmse, predict, test, fit_seconds) -> dict:
    X_test = test[FEATURES].to_numpy(dtype=float)
    pred = predict(X_test)
    conditions = test[FEATURES[:3]].drop_duplicates().to_numpy(dtype=float)
    return {
        "model": name,
        "cv_rmse_mean": float(np.mean(fold_rmse)),
        "cv_rmse_std": float(np.std(fold_rmse)),
        "cv_rmse_folds": [float(v) for v in fold_rmse],
        "holdout": metrics(test[TARGET].to_numpy(dtype=float), pred),
        "holdout_regimes": regime_metrics(test, pred),
        "monotonic_violation_rate": monotonic_violation_rate(predict, conditions, OD_GRID),
        "monotonic_conditions": int(len(conditions)),
        "fit_seconds": float(fit_seconds),
    }


def _speed_rows(train: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = train[FEATURES].min().to_numpy(dtype=float)
    hi = train[FEATURES].max().to_numpy(dtype=float)
    return rng.uniform(lo, hi, size=(n, len(FEATURES)))


def _time_predict(booster: lgb.Booster, X: np.ndarray, num_threads: int) -> list[float]:
    times = []
    for _ in range(SPEED_REPEATS):
        t0 = time.perf_counter()
        booster.predict(X, num_threads=num_threads)
        times.append(time.perf_counter() - t0)
    return times


def run_lightgbm(train, test) -> tuple[dict, lgb.Booster]:
    log("LightGBM: grid search (num_leaves x learning_rate) by grouped 5-fold CV ...")
    t0 = time.perf_counter()
    best, grid = tune_lightgbm(train, SEED)
    booster = fit_lightgbm(train, SEED, best)
    fit_seconds = time.perf_counter() - t0
    chosen = next(
        g for g in grid
        if g["num_leaves"] == best["num_leaves"] and g["learning_rate"] == best["learning_rate"]
    )
    predict = lambda X: booster.predict(X).clip(*OD_RANGE)
    row = _summary("LightGBM", chosen["cv_rmse_folds"], predict, test, fit_seconds)
    row["best_params"] = booster.tuned_params
    row["tuning_grid"] = [{k: v for k, v in g.items() if k != "oof"} for g in grid]
    row["cv_note"] = (
        "CV RMSE of the selected grid point; selection over 6 points on the same folds "
        "makes it slightly optimistic."
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RESULTS_DIR / "lightgbm_v1_model.txt"
    booster.save_model(str(model_path))
    row["model_path"] = str(model_path)
    row["model_mb"] = model_path.stat().st_size / 1e6

    log(f"LightGBM: timing direct predict on {SPEED_ROWS:.0e} rows x {SPEED_REPEATS} ...")
    X = _speed_rows(train, SPEED_ROWS, SEED)
    all_threads = os.cpu_count() or 1
    t_all = _time_predict(booster, X, all_threads)
    t_4 = _time_predict(booster, X, 4)
    row["seconds_1e8"] = float(np.median(t_all) * 10)
    row["speed"] = {
        "method": "booster.predict on 1e7 uniform rows within training feature ranges, x10",
        "rows": SPEED_ROWS,
        "repeats_seconds_1e7": t_all,
        "threads": all_threads,
        "seconds_1e8_4_threads": float(np.median(t_4) * 10),
        "repeats_seconds_1e7_4_threads": t_4,
        "cpu": platform.processor(),
    }
    return row, booster


def run_extra_trees(train, test) -> dict:
    log("Extra Trees: grouped 5-fold CV + final fit ...")
    t0 = time.perf_counter()
    fold_rmse = []
    for k, (tr, va) in enumerate(cv_folds(train, seed=SEED), start=1):
        m = fit_extra_trees(train.iloc[tr].reset_index(drop=True), SEED + k)
        pred = m.predict(train.iloc[va][FEATURES].to_numpy(dtype=float))
        fold_rmse.append(metrics(train.iloc[va][TARGET].to_numpy(dtype=float), pred)["rmse"])
    model = fit_extra_trees(train, SEED)
    fit_seconds = time.perf_counter() - t0
    predict = lambda X: model.predict(X).clip(*OD_RANGE)
    return _summary("Extra Trees", fold_rmse, predict, test, fit_seconds)


def run_hybrid(train, test) -> dict:
    log("Hybrid (Extra Trees + Fourier residual MLP x3): grouped 5-fold CV + final fit ...")
    t0 = time.perf_counter()
    model = fit_hybrid(train, SEED, log=log)
    fit_seconds = time.perf_counter() - t0
    row = _summary("Hybrid", model.cv["fold_rmse"], model.predict, test, fit_seconds)
    row["blend_tree_weight"] = model.blend_weight
    row["cv_detail"] = {k: v for k, v in model.cv.items() if k != "oof"}
    row["cv_note"] = "Blend CV RMSE uses cross-fitted weights (each fold's weight from the other folds' OOF)."
    return row


def _table(models: dict) -> str:
    head = f"{'model':<12}{'CV RMSE':>18}{'HO RMSE':>10}{'HO MAE':>9}{'HO R2':>9}{'OD0-4':>8}{'OD4.5-8':>9}{'mono':>8}"
    lines = [head, "-" * len(head)]
    for key, r in models.items():
        reg = r["holdout_regimes"]
        lines.append(
            f"{key:<12}{r['cv_rmse_mean']:>10.4f}+-{r['cv_rmse_std']:<6.4f}"
            f"{r['holdout']['rmse']:>10.4f}{r['holdout']['mae']:>9.4f}{r['holdout']['r2']:>9.4f}"
            f"{reg['true_od_0_to_4']['rmse']:>8.4f}{reg['true_od_4_5_to_8']['rmse']:>9.4f}"
            f"{r['monotonic_violation_rate']:>8.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    t_start = time.perf_counter()
    df = load_dataset()
    train, test = split_conditions(df)
    cond = FEATURES[:3]
    log(
        f"V1 split: train {len(train)} rows / {train.groupby(cond).ngroups} conditions; "
        f"test {len(test)} rows / {test.groupby(cond).ngroups} conditions"
    )
    lgb_row, _ = run_lightgbm(train, test)
    et_row = run_extra_trees(train, test)
    hy_row = run_hybrid(train, test)
    models = {"lightgbm": lgb_row, "extra_trees": et_row, "hybrid": hy_row}

    gate_input = {
        "hybrid": {"rmse": hy_row["holdout"]["rmse"], "mae": hy_row["holdout"]["mae"]},
        "lightgbm": {
            "rmse": lgb_row["holdout"]["rmse"],
            "mae": lgb_row["holdout"]["mae"],
            "seconds_1e8": lgb_row["seconds_1e8"],
            "model_mb": lgb_row["model_mb"],
        },
    }
    verdict = gate(gate_input)
    result = {
        "data_file": str(DATA_CSV),
        "max_half_angle_deg": 30.0,
        "seed": SEED,
        "split": {
            "method": "condition-level 80/20 holdout, stratified by half-angle; 5-fold StratifiedGroupKFold CV on training conditions",
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_conditions": int(train.groupby(cond).ngroups),
            "test_conditions": int(test.groupby(cond).ngroups),
        },
        "prediction_clip": list(OD_RANGE),
        "monotonic_od_grid": {"start": 0.0, "stop": 8.0, "step": 0.05, "points": int(len(OD_GRID))},
        "models": models,
        "gate": {
            "inputs": gate_input,
            "checks": gate_checks(gate_input),
            "verdict": verdict,
            "criteria": "LightGBM holdout RMSE and MAE <= 1.1 x hybrid; seconds_1e8 <= 120; model_mb <= 20 (spec 2.2)",
        },
        "total_seconds": time.perf_counter() - t_start,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "v1_benchmark.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log(_table(models))
    log(
        f"LightGBM: params {lgb_row['best_params']}; model {lgb_row['model_mb']:.2f} MB; "
        f"seconds_1e8 {lgb_row['seconds_1e8']:.1f} s ({lgb_row['speed']['threads']} threads), "
        f"{lgb_row['speed']['seconds_1e8_4_threads']:.1f} s (4 threads)"
    )
    log(f"Gate checks: {gate_checks(gate_input)}")
    log(f"Wrote {out}")
    log(f"GATE: {verdict}")


if __name__ == "__main__":
    main()
