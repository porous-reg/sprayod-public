"""PO1 mass validation: frame rules (tau, I0, SOI, EOI, exit, lit region, drift).

Amended 2026-12-02 per the spec change log (commit 6f1a136). Pure functions; the
pipeline order is wired in Task 3.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_erosion

from . import DT_S

TRIGGER_IMAGES = (-1, 0, 1)  # camera image numbers with abnormal brightness
LIT_FRAC = 0.3
LIT_PCT = 99
REF_TAU = 0.05
REF_PCT = 95
SOI_FLOOR = 0.02
EXIT_FLOOR = 0.02
BAND_PX = 5
NOZZLE_ROWS = 64


def trigger_excluded(image_nos) -> np.ndarray:
    """True for frames whose camera image number is a trigger frame (-1, 0, +1)."""
    return np.isin(np.asarray(image_nos), TRIGGER_IMAGES)


def lit_mask(i0_prov: np.ndarray) -> np.ndarray:
    """Illuminated region B = I0_prov >= 0.3 * P99(I0_prov)."""
    i0 = np.asarray(i0_prov, dtype=np.float64)
    return i0 >= LIT_FRAC * np.percentile(i0, LIT_PCT)


def drift_scale(stack: np.ndarray, i0: np.ndarray, lit: np.ndarray, use) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame illumination gain s_t and the reference-pixel mask.

    Pass 1: s1_t = median(I_t / I0 over lit); tau1 = -ln(I / (s1_t * I0)).
    ref = lit pixels whose P95 of tau1 over the frames with ``use`` True is < 0.05.
    Pass 2: s_t = median(I_t / I0 over ref). Works frame by frame / in row blocks.
    """
    i0 = np.asarray(i0, dtype=np.float32)
    lit = np.asarray(lit, dtype=bool)
    use = np.asarray(use, dtype=bool)
    n, h, _ = stack.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        s1 = np.array([np.median(stack[t][lit] / i0[lit]) for t in range(n)], dtype=np.float64)
        idx = np.nonzero(use)[0]
        p = np.empty(i0.shape, np.float32)
        step = 64
        for r in range(0, h, step):
            blk = slice(r, r + step)
            tau1 = -np.log(stack[idx, blk, :] / (s1[idx, None, None].astype(np.float32) * i0[blk]))
            p[blk] = np.percentile(tau1, REF_PCT, axis=0)
        ref = lit & (p < REF_TAU)  # NaN compares False
        if not ref.any():
            raise ValueError("no reference pixels")
        scale = np.array([np.median(stack[t][ref] / i0[ref]) for t in range(n)], dtype=np.float64)
    return scale, ref


def tau_stack(stack: np.ndarray, i0: np.ndarray, sat: float, scale=None, lit=None) -> tuple[np.ndarray, int]:
    """tau = -ln(I / (scale_t * I0)), float32, plus the NaN count.

    ``stack`` is raw - BlackLevel, as returned by ``load_cine``. ``sat`` is compared
    with that same value (raw - BlackLevel counts), so pass e.g. 4095 - BlackLevel.
    NaN where I <= 0, I0 <= 0 or I >= sat (counted). Pixels outside ``lit`` are NaN
    but not counted. ``scale`` None means 1.
    """
    i = np.asarray(stack, dtype=np.float32)
    i0 = np.asarray(i0, dtype=np.float32)
    bad = (i <= 0) | (i0 <= 0) | (i >= sat)
    ref = i0 if scale is None else i0 * np.asarray(scale, dtype=np.float32)[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = (-np.log(i / ref)).astype(np.float32)
    tau[bad] = np.nan
    if lit is None:
        return tau, int(bad.sum())
    lit = np.asarray(lit, dtype=bool)
    n_nan = int((bad & lit).sum())
    tau[:, ~lit] = np.nan
    return tau, n_nan


def soi_frame(totals, image_nos) -> int:
    """First frame with image number >= 2 whose total exceeds the noise of the base frames.

    Base = frames 0-2 (image numbers must be <= -2). threshold = max(median(base) +
    5 * 1.4826 * MAD(base), 0.02 * nanmax(totals)). Trigger frames (-1, 0, +1) are never
    searched. This no longer calls ``g3_mass.soi_cell`` (which has no image numbers or floor).
    """
    x = np.asarray(totals, dtype=float)
    nos = np.asarray(image_nos)
    if (nos[:3] > -2).any():
        raise ValueError("no pre-trigger base")
    b = x[:3]
    med = float(np.median(b))
    sig = 1.4826 * max(float(np.median(np.abs(b - med))), 1e-12)
    thr = max(med + 5.0 * sig, SOI_FLOOR * float(np.nanmax(x)))
    hit = np.nonzero((nos >= 2) & (x > thr))[0]
    if hit.size == 0:
        raise ValueError("no SOI")
    return int(hit[0])


def i0_image(stack: np.ndarray, soi: int, excluded) -> np.ndarray:
    """Mean of frames 0 .. soi-3 that are not excluded (trigger frames); at least 3 are needed."""
    keep = ~np.asarray(excluded, dtype=bool)[: max(soi - 2, 0)]
    idx = np.nonzero(keep)[0]
    if idx.size < 3:
        raise ValueError("fewer than 3 I0 frames")
    return stack[idx].mean(axis=0, dtype=np.float64).astype(np.float32)


def eoi_frame(soi: int, width_us: float) -> int:
    """End of injection: SOI + ceil(width / frame period)."""
    return int(soi + math.ceil(width_us / (DT_S * 1e6)))


def band_mask(lit: np.ndarray) -> np.ndarray:
    """Edge band of the lit region (lit minus its 5 px erosion); rows < 64 (nozzle side) excluded."""
    lit = np.asarray(lit, dtype=bool)
    b = lit & ~binary_erosion(lit, iterations=BAND_PX)
    b[:NOZZLE_ROWS] = False
    return b


def exit_frame(band_sums, totals, soi: int, thr: float = 0.005) -> int:
    """First frame k >= soi that leaves the field; len(totals) if none.

    Exit if (total >= 0.02 * max total and band/total > thr), or (after the peak and
    total < 0.02 * max total: the spray is gone, ratios are meaningless).
    """
    b = np.asarray(band_sums, dtype=float)
    t = np.asarray(totals, dtype=float)
    fl = EXIT_FLOOR * float(np.nanmax(t))
    kmax = int(np.nanargmax(t))
    for k in range(soi, len(t)):
        if t[k] >= fl and b[k] / t[k] > thr:
            return k
        if k > kmax and t[k] < fl:
            return k
    return len(t)
