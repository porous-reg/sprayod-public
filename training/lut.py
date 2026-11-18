"""Precomputed 4-D lookup table (half-angle, N_eq, diameter, Measured OD) -> True OD.

The table is filled offline from a fitted model (the hybrid), each Measured-OD
curve is made non-decreasing (default ``support_isotonic``: isotonic regression
inside the node's widened Measured-OD support, running min/max extension
outside; see ``make_monotone``), and the shipped engine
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
    "tau_meas": np.round(np.arange(-0.2, 8.0001, 0.01), 4),  # 821 points (user decision 2026-10-15)
}


def subdivided_diameters(k_small: int, k_large: int, split_um: float = 8.549) -> np.ndarray:
    """Training diameters with each interval cut into k equal steps in log d.

    k_small for intervals whose upper end is <= split_um, k_large above. The training
    diameters stay nodes (and, for even k, the A1 geometric midpoints).
    """
    out = []
    for a, b in zip(_TRAIN_DIAMETERS[:-1], _TRAIN_DIAMETERS[1:]):
        k = k_small if b <= split_um + 1e-9 else k_large
        out.append(a)  # exact training diameter
        out.extend(np.exp(np.linspace(np.log(a), np.log(b), k + 1))[1:-1])
    out.append(_TRAIN_DIAMETERS[-1])
    return np.array(out)


# S1 (A2 Task 4): the A1 residual table on other axes; the runtime reads it unchanged.
# Chosen on V2+V2b (training/results/a2/s1_explore*.json): the gain needs a finer half-angle AND a
# finer diameter axis together; N_eq 0.25 -> 0.5 (the training levels) and tau 0.01 -> 0.02 cost
# < 0.0005 pooled RMSE and keep lut.npz near 11 MiB.
TABLE_AXES_S1: dict[str, np.ndarray] = {
    "half_angle_deg": np.arange(0, 30.0001, 1.25),  # 25 nodes
    "n_eq": np.arange(1.0, 8.0001, 0.5),  # 15 nodes = the training N_eq levels
    "diameter_um": subdivided_diameters(6, 4),  # 37 nodes: 6 log steps (~5 % in d) per training interval below 8.549 um, 4 above
    "tau_meas": np.round(np.arange(-0.2, 8.0001, 0.02), 4),  # 411 points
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


# --- Monotone variants (A1 variant round) -------------------------------------

TABLE_AXES_TAU001 = TABLE_AXES  # the default axes (tau step 0.01)
# Original A1 axes (tau step 0.02, 411 points), kept for the paper's comparison.
TABLE_AXES_TAU002: dict[str, np.ndarray] = {
    **{k: v for k, v in TABLE_AXES.items() if k != "tau_meas"},
    "tau_meas": np.round(np.arange(-0.2, 8.0001, 0.02), 4),
}
MONOTONE_METHODS = ("full_isotonic", "support_isotonic")
DEFAULT_MONOTONE = "support_isotonic"  # user decision 2026-10-15; full_isotonic kept for comparison
SUPPORT_WIDEN = 0.25


def node_support(axes: dict, support: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Measured-OD [lo, hi] at every (half, n_eq, d) table node.

    Linear (Delaunay) interpolation of the conditions' measured_od min/max over
    normalized (half_angle, f_stop, log diameter); nearest-condition fallback
    outside the hull. Shapes (n_half, n_neq, n_d).
    """
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    pts = np.column_stack([
        support[_CONDITION[0]].to_numpy(dtype=float),
        support[_CONDITION[1]].to_numpy(dtype=float),
        np.log(support[_CONDITION[2]].to_numpy(dtype=float)),
    ])
    lo_p, span = pts.min(axis=0), np.ptp(pts, axis=0)
    span[span == 0] = 1.0
    norm = (pts - lo_p) / span
    ax = _axes_list(axes)
    g = np.meshgrid(ax[0], ax[1], np.log(ax[2]), indexing="ij")
    q = (np.column_stack([v.ravel() for v in g]) - lo_p) / span
    out = []
    for col in ("measured_od_min", "measured_od_max"):
        v = support[col].to_numpy(dtype=float)
        lin = LinearNDInterpolator(norm, v)(q)
        bad = np.isnan(lin)
        if bad.any():
            lin[bad] = NearestNDInterpolator(norm, v)(q[bad])
        out.append(lin.reshape(g[0].shape))
    return out[0], out[1]


def monotone_extend(curve: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Isotonic on curve[start:stop]; outside, extend non-decreasingly.

    Below the segment: running minimum going downward (v[i] = min(raw[i], v[i+1])).
    Above it: running maximum going upward (v[i] = max(raw[i], v[i-1])).
    """
    raw = np.asarray(curve, dtype=np.float64)
    v = raw.copy()
    v[start:stop] = isotonic_regression(raw[start:stop], increasing=True)
    if start > 0:
        below = np.minimum.accumulate(np.concatenate([[v[start]], raw[:start][::-1]]))
        v[:start] = below[1:][::-1]
    if stop < len(v):
        above = np.maximum.accumulate(np.concatenate([[v[stop - 1]], raw[stop:]]))
        v[stop:] = above[1:]
    return v


def enforce_monotone_support(
    table: np.ndarray, axes: dict, lo: np.ndarray, hi: np.ndarray, widen: float = SUPPORT_WIDEN
) -> np.ndarray:
    """Per curve: isotonic inside [lo - widen, hi + widen] (clipped to tau axis), extension outside."""
    tau = np.asarray(axes["tau_meas"], dtype=float)
    out = np.empty(table.shape, dtype=np.float64)
    for idx in np.ndindex(table.shape[:-1]):
        a = int(np.searchsorted(tau, lo[idx] - widen - 1e-9, side="left"))
        b = int(np.searchsorted(tau, hi[idx] + widen + 1e-9, side="right"))
        a, b = min(a, len(tau) - 1), max(b, a + 1)
        out[idx] = monotone_extend(table[idx], a, min(b, len(tau)))
    return out.astype(np.float32)


def make_monotone(
    table: np.ndarray, axes: dict, support: pd.DataFrame | None = None, method: str = DEFAULT_MONOTONE
) -> np.ndarray:
    """Monotone step used to build the shipped table (``method`` in MONOTONE_METHODS)."""
    if method == "full_isotonic":
        return enforce_monotone(table)
    if method == "support_isotonic":
        if support is None:
            raise ValueError("support_isotonic needs the condition support table")
        lo, hi = node_support(axes, support)
        return enforce_monotone_support(table, axes, lo, hi)
    raise ValueError(f"unknown monotone method {method!r}")
