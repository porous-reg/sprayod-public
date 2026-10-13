"""Error metrics, regime breakdown and monotonicity check (V1 validation)."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from training.data import TARGET

_ANGLE = "diffuser_half_angle_deg"


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Same definitions as the 2026-09-13 modern-model benchmark ``metrics()``."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_pred - y_true
    abs_error = np.abs(residual)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(np.mean(residual)),
        "p95_abs_error": float(np.percentile(abs_error, 95)),
        "within_0_25": float(np.mean(abs_error <= 0.25)),
        "within_0_50": float(np.mean(abs_error <= 0.50)),
    }


def regime_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, dict[str, float]]:
    """Metrics for true_od 0-4, true_od 4.5-8 and each diffuser half-angle."""
    y = frame[TARGET].to_numpy(dtype=float)
    angle = frame[_ANGLE].to_numpy(dtype=float)
    masks = {"true_od_0_to_4": y <= 4.0, "true_od_4_5_to_8": y >= 4.5}
    for a in sorted(np.unique(angle)):
        masks[f"angle_{a:g}"] = np.isclose(angle, a)
    return {
        name: {"rows": int(mask.sum()), **metrics(y[mask], prediction[mask])}
        for name, mask in masks.items()
        if mask.any()
    }


def monotonic_violation_rate(
    predict: Callable[[np.ndarray], np.ndarray],
    conditions: np.ndarray,
    od_grid: np.ndarray,
) -> float:
    """Fraction of consecutive Measured-OD grid steps where predicted True OD decreases.

    ``conditions`` rows are (half_angle, f_stop, diameter). Each condition is
    swept over ``od_grid`` as the measured_od input. A step counts as a
    violation when prediction[i+1] < prediction[i] (strict; flat steps pass).
    """
    conditions = np.atleast_2d(np.asarray(conditions, dtype=float))
    od_grid = np.asarray(od_grid, dtype=float)
    n_c, n_g = len(conditions), len(od_grid)
    X = np.empty((n_c * n_g, 4), dtype=float)
    X[:, :3] = np.repeat(conditions, n_g, axis=0)
    X[:, 3] = np.tile(od_grid, n_c)
    pred = np.asarray(predict(X), dtype=float).reshape(n_c, n_g)
    steps = np.diff(pred, axis=1)
    return float(np.mean(steps < 0.0))
