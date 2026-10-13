"""Precomputed 4-D lookup table (half-angle, N_eq, diameter, Measured OD) -> True OD.

The table is filled offline from a fitted model (the hybrid), each Measured-OD
curve is made non-decreasing by isotonic regression, and the shipped engine
interpolates it (linear in half-angle and N_eq, linear in log(diameter), then
along tau). ``table_predict`` is the reference evaluator used for V1 evaluation
and as the oracle for the numpy-only runtime.

Axis order follows ``training.data.FEATURES``: N_eq is the ``f_stop`` feature.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from sklearn.isotonic import isotonic_regression

from training.data import FEATURES

_TRAIN_DIAMETERS = np.array([2.5, 3.4, 4.623, 6.287, 8.549, 11.626, 15.81, 21.5])
_MIDPOINTS = np.sqrt(_TRAIN_DIAMETERS[:-1] * _TRAIN_DIAMETERS[1:])

TABLE_AXES: dict[str, np.ndarray] = {
    "half_angle_deg": np.arange(0, 30.0001, 2.5),
    "n_eq": np.arange(1.0, 8.0001, 0.25),
    "diameter_um": np.sort(np.concatenate([_TRAIN_DIAMETERS, _MIDPOINTS])),
    "tau_meas": np.round(np.arange(-0.2, 8.0001, 0.02), 4),
}
AXIS_KEYS = ("half_angle_deg", "n_eq", "diameter_um", "tau_meas")
_CONDITION = FEATURES[:3]
_MEASURED = FEATURES[3]


def _axes_list(axes: dict) -> list[np.ndarray]:
    return [np.asarray(axes[k], dtype=float) for k in AXIS_KEYS]


def build_table(
    predict: Callable[[np.ndarray], np.ndarray],
    axes: dict = TABLE_AXES,
    batch: int = 2_000_000,
) -> np.ndarray:
    """Evaluate ``predict`` on every grid node; rows are in FEATURES order. Raw (no monotone step)."""
    ax = _axes_list(axes)
    shape = tuple(len(a) for a in ax)
    n = int(np.prod(shape))
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch):
        idx = np.arange(start, min(start + batch, n))
        sub = np.unravel_index(idx, shape)
        X = np.column_stack([a[i] for a, i in zip(ax, sub)])
        out[start : start + len(idx)] = np.asarray(predict(X), dtype=float)
    return out.reshape(shape)


def enforce_monotone(table: np.ndarray) -> np.ndarray:
    """Isotonic regression (non-decreasing, equal weights) along the last axis of every curve."""
    flat = np.asarray(table, dtype=np.float64).reshape(-1, table.shape[-1])
    out = np.empty_like(flat)
    for i, curve in enumerate(flat):
        out[i] = isotonic_regression(curve, increasing=True)
    return out.reshape(table.shape).astype(np.float32)


def table_predict(table: np.ndarray, axes: dict, X: np.ndarray) -> np.ndarray:
    """Reference evaluator: multilinear over (half, n_eq, log d, tau).

    Inputs outside an axis are clamped to its edge (edge value, as ``np.interp`` does).
    """
    ax = _axes_list(axes)
    grid = (ax[0], ax[1], np.log(ax[2]), ax[3])
    X = np.atleast_2d(np.asarray(X, dtype=float))
    pts = np.column_stack([X[:, 0], X[:, 1], np.log(X[:, 2]), X[:, 3]])
    for j, g in enumerate(grid):
        pts[:, j] = np.clip(pts[:, j], g[0], g[-1])
    interp = RegularGridInterpolator(grid, np.asarray(table, dtype=float), method="linear")
    return interp(pts)


def support_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed Measured-OD min/max per (half-angle, f_stop, diameter) condition."""
    g = frame.groupby(_CONDITION, sort=True)[_MEASURED]
    return pd.DataFrame({"measured_od_min": g.min(), "measured_od_max": g.max()}).reset_index()


def support_mask(frame_or_X, support_table: pd.DataFrame) -> np.ndarray:
    """True where measured_od lies inside [min, max] of its condition's observed support.

    Rows whose condition is not in ``support_table`` are False.
    """
    if isinstance(frame_or_X, pd.DataFrame):
        X = frame_or_X[FEATURES].to_numpy(dtype=float)
    else:
        X = np.atleast_2d(np.asarray(frame_or_X, dtype=float))
    q = pd.DataFrame(X[:, :3], columns=_CONDITION)
    q["_row"] = np.arange(len(q))
    sup = support_table.astype({c: float for c in _CONDITION})
    m = q.merge(sup, on=_CONDITION, how="left").sort_values("_row")
    lo = m["measured_od_min"].to_numpy(dtype=float)
    hi = m["measured_od_max"].to_numpy(dtype=float)
    od = X[:, 3]
    with np.errstate(invalid="ignore"):
        return (od >= lo) & (od <= hi)
