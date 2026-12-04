"""Tree model fitters for the V1 benchmark: LightGBM and Extra Trees."""
from __future__ import annotations

import itertools
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split

from training.data import FEATURES, SEED, TARGET, cv_folds

_CONDITION = FEATURES[:3]
_ANGLE = "diffuser_half_angle_deg"

LGB_NUM_LEAVES = (31, 63, 127)
LGB_LEARNING_RATES = (0.03, 0.05)
LGB_MAX_ROUNDS = 20000
LGB_EARLY_STOPPING = 200
INNER_VALID_FRACTION = 0.12


def grouped_inner_split(
    frame: pd.DataFrame, seed: int, valid_fraction: float = INNER_VALID_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole conditions (angle-stratified) for early stopping."""
    conditions = frame[_CONDITION].drop_duplicates().reset_index(drop=True)
    _, valid_c = train_test_split(
        conditions, test_size=valid_fraction, random_state=seed, stratify=conditions[_ANGLE]
    )
    valid_keys = set(map(tuple, valid_c.to_numpy()))
    is_valid = np.fromiter(
        (tuple(r) in valid_keys for r in frame[_CONDITION].to_numpy()),
        dtype=bool,
        count=len(frame),
    )
    return np.flatnonzero(~is_valid), np.flatnonzero(is_valid)


def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame[FEATURES].to_numpy(dtype=float), frame[TARGET].to_numpy(dtype=float)


def _lgb_params(params: dict, seed: int) -> dict:
    return {
        "objective": "regression",
        "num_leaves": int(params["num_leaves"]),
        "learning_rate": float(params["learning_rate"]),
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 8,
        "verbosity": -1,
    }


def lightgbm_rounds(train: pd.DataFrame, seed: int, params: dict) -> int:
    """Number of boosting rounds chosen by early stopping on a grouped inner split."""
    fit_idx, val_idx = grouped_inner_split(train, seed)
    x_fit, y_fit = _xy(train.iloc[fit_idx])
    x_val, y_val = _xy(train.iloc[val_idx])
    booster = lgb.train(
        _lgb_params(params, seed),
        lgb.Dataset(x_fit, y_fit),
        num_boost_round=LGB_MAX_ROUNDS,
        valid_sets=[lgb.Dataset(x_val, y_val)],
        callbacks=[lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False)],
    )
    return int(booster.best_iteration)


def fit_lightgbm(
    train: pd.DataFrame, seed: int, params: dict | None = None
) -> lgb.Booster:
    """Fit LightGBM on all of ``train``.

    If ``params`` is None, ``num_leaves`` and ``learning_rate`` are tuned by
    grouped CV (``tune_lightgbm``). The number of rounds is set by early
    stopping on a grouped inner split, then the model is refit on all of
    ``train`` with that number of rounds. The values used are kept on the
    returned booster as the Python attribute ``tuned_params``.
    """
    if params is None:
        params, _ = tune_lightgbm(train, seed)
    rounds = int(params.get("n_estimators") or lightgbm_rounds(train, seed, params))
    x, y = _xy(train)
    booster = lgb.train(_lgb_params(params, seed), lgb.Dataset(x, y), num_boost_round=rounds)
    booster.tuned_params = {
        "num_leaves": int(params["num_leaves"]),
        "learning_rate": float(params["learning_rate"]),
        "n_estimators": rounds,
    }
    return booster


def tune_lightgbm(
    train: pd.DataFrame,
    seed: int,
    num_leaves: tuple[int, ...] = LGB_NUM_LEAVES,
    learning_rates: tuple[float, ...] = LGB_LEARNING_RATES,
    n_splits: int = 5,
) -> tuple[dict, list[dict]]:
    """Grid search by mean grouped-CV RMSE. Returns (best_params, grid rows)."""
    folds = cv_folds(train, n_splits=n_splits, seed=seed)
    grid: list[dict] = []
    for leaves, lr in itertools.product(num_leaves, learning_rates):
        params = {"num_leaves": leaves, "learning_rate": lr}
        fold_rmse, fold_rounds = [], []
        oof = np.full(len(train), np.nan)
        for tr, va in folds:
            fold_train = train.iloc[tr].reset_index(drop=True)
            booster = fit_lightgbm(fold_train, seed, params)
            pred = booster.predict(train.iloc[va][FEATURES].to_numpy(dtype=float))
            oof[va] = pred
            y = train.iloc[va][TARGET].to_numpy(dtype=float)
            fold_rmse.append(math.sqrt(float(np.mean((pred - y) ** 2))))
            fold_rounds.append(booster.tuned_params["n_estimators"])
        grid.append(
            {
                **params,
                "cv_rmse_mean": float(np.mean(fold_rmse)),
                "cv_rmse_std": float(np.std(fold_rmse)),
                "cv_rmse_folds": fold_rmse,
                "fold_rounds": fold_rounds,
                "oof": oof,
            }
        )
    best = min(grid, key=lambda r: r["cv_rmse_mean"])
    return {"num_leaves": best["num_leaves"], "learning_rate": best["learning_rate"]}, grid


def fit_extra_trees(
    train: pd.DataFrame, seed: int, n_estimators: int = 350
) -> ExtraTreesRegressor:
    """Extra Trees as in the 2026-09-13 benchmark; fitted on numpy (FEATURES order)."""
    x, y = _xy(train)
    return ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=1.0,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=-1,
    ).fit(x, y)


__all__ = [
    "SEED",
    "fit_extra_trees",
    "fit_lightgbm",
    "grouped_inner_split",
    "lightgbm_rounds",
    "tune_lightgbm",
]
