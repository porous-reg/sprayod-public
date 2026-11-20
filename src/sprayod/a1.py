"""A1 curve: tau_true(tau) = tau / R + resid(tau), made monotone and anchored at 0.

R is the Nunes single-scattering ratio of the user condition (computed at run
time); resid is the residual on the tau axis: the ET-C table row (lut.npz key "resid_od",
engine a1_resid_nunes) or the MLP ensemble output (mlp.npz, engine a2_mlp, sprayod.mlp_runtime).
The card field "origin_rule" records the post-processing implemented by
``assemble_curve``:

    if c(0) > 0: line c(m_c)*tau/m_c on [0, m_c), m_c = first tau > 0 with c >= 0.5;
    c(tau<0) = 0; isotonic; clip [0, 8]

Notes on edge cases:
- If c(0) >= 0.5, the first tau >= 0 with c >= 0.5 is tau = 0 itself and the
  line would be empty. We then take m_c = first tau > 0 with c >= 0.5, so that
  c(0) = 0 still holds. (When c(0) < 0.5 the two definitions are the same.)
- If no tau > 0 has c >= 0.5, the line step is skipped and c(0) stays > 0.
  With tau / R up to 8 / R >= 8 this does not happen for a valid R in (0, 1].
- Isotonic regression runs on the full axis. It cannot lift c(0): every value
  at tau <= 0 is <= 0 before the fit, and the PAV value at tau = 0 is
  max over a <= i0 of min over b >= i0 of mean(c[a..b]) <= mean(c[a..i0]) <= 0.
  Values pulled below 0 are set back to 0 by the clip.
"""
from __future__ import annotations

import numpy as np

C_MAX = 8.0
LINE_LEVEL = 0.5


def nunes_ratio(half_angle_deg: float, n_eq: float, diameter_um: float) -> float:
    """sprayod.nunes.ratio.nunes_ratio, imported on first use (miepython import is slow)."""
    from .nunes.ratio import nunes_ratio as _nunes_ratio

    return _nunes_ratio(half_angle_deg, n_eq, diameter_um)


_R_CACHE: dict[tuple[float, float, float], float] = {}  # module level: shared by all Corrector instances


def condition_ratio(half_angle_deg: float, n_eq: float, diameter_um: float) -> float:
    """Validated Nunes R of a condition, cached per (HA, n_eq, d) rounded to 9 decimals.

    R depends only on the condition and the fixed THETA_MAX, so the cache is shared.
    """
    k = (round(float(half_angle_deg), 9), round(float(n_eq), 9), round(float(diameter_um), 9))
    if k not in _R_CACHE:
        r = float(nunes_ratio(*k))
        if not (np.isfinite(r) and 0.0 < r <= 1.0):
            raise RuntimeError(f"invalid Nunes ratio R={r!r} for HA={k[0]}, n_eq={k[1]}, d={k[2]} um (need 0 < R <= 1)")
        _R_CACHE[k] = r
    return _R_CACHE[k]


def check_card_matches_runtime(card: dict) -> None:
    """The card must describe the R method this runtime implements."""
    from .nunes.ratio import THETA_MAX

    if card.get("r_method") != "nunes_pyramid_tan":
        raise RuntimeError(f"model card r_method {card.get('r_method')!r} != 'nunes_pyramid_tan'")
    t = card.get("theta_max_rad")
    if t is None or abs(float(t) - THETA_MAX) > 1e-12:
        raise RuntimeError(f"model card theta_max_rad {t!r} != runtime THETA_MAX {THETA_MAX!r}")


def isotonic_increasing(y) -> np.ndarray:
    """Least-squares non-decreasing fit (pool adjacent violators, equal weights)."""
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    means = np.empty(n)
    counts = np.empty(n, dtype=np.intp)  # intp: wasm32 (Pyodide) np.repeat rejects int64
    top = -1
    for v in y:
        top += 1
        means[top], counts[top] = v, 1
        while top > 0 and means[top - 1] > means[top]:
            c = counts[top - 1] + counts[top]
            means[top - 1] = (means[top - 1] * counts[top - 1] + means[top] * counts[top]) / c
            counts[top - 1] = c
            top -= 1
    return np.repeat(means[: top + 1], counts[: top + 1])


def assemble_curve(tau_axis: np.ndarray, resid: np.ndarray, R: float) -> np.ndarray:
    """Final monotone true-OD curve on tau_axis, clipped to [0, 8]."""
    tau = np.asarray(tau_axis, dtype=np.float64)
    c = tau / float(R) + np.asarray(resid, dtype=np.float64)
    zero = np.flatnonzero(tau == 0.0)
    if zero.size != 1:
        raise ValueError("tau axis must contain exactly one 0.0 node")
    i0 = int(zero[0])
    if c[i0] > 0:
        hits = np.flatnonzero((tau > 0) & (c >= LINE_LEVEL))
        if hits.size:
            m = int(hits[0])
            c[i0:m] = c[m] * tau[i0:m] / tau[m]
    c[tau < 0] = 0.0
    return np.clip(isotonic_increasing(c), 0.0, C_MAX)
