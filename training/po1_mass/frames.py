"""PO1 mass validation: frame rules (tau, I0, SOI, EOI, exit) (Task 2)."""
from __future__ import annotations

import math

import numpy as np

from training.g3_mass import soi_cell

from . import DT_S


def soi_frame(totals) -> int:
    """First frame whose total exceeds the noise of frames 0-2 (5 sigma, robust)."""
    try:
        return soi_cell(totals, base=slice(0, 3), k_sigma=5.0)
    except ValueError:
        raise ValueError("no SOI") from None


def i0_image(stack: np.ndarray, soi: int) -> np.ndarray:
    """Reference image I0: mean of frames 0 .. soi-3 (two frames of margin before the SOI)."""
    if soi - 2 < 3:
        raise ValueError("fewer than 3 I0 frames")
    return stack[: soi - 2].mean(axis=0, dtype=np.float64).astype(np.float32)


def tau_stack(stack: np.ndarray, i0: np.ndarray, sat: float) -> tuple[np.ndarray, int]:
    """tau = -ln(I / I0), float32, plus the number of NaN pixels.

    ``stack`` is raw - BlackLevel, as returned by ``load_cine``. ``sat`` is compared
    with that same value (raw - BlackLevel counts), so pass e.g. 4095 - BlackLevel.
    NaN where I <= 0, I0 <= 0 or I >= sat.
    """
    i = np.asarray(stack, dtype=np.float32)
    i0 = np.asarray(i0, dtype=np.float32)
    bad = (i <= 0) | (i0 <= 0) | (i >= sat)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = -np.log(i / i0)
    tau = tau.astype(np.float32)
    tau[bad] = np.nan
    return tau, int(np.isnan(tau).sum())


def eoi_frame(soi: int, width_us: float) -> int:
    """End of injection: SOI + ceil(width / frame period)."""
    return int(soi + math.ceil(width_us / (DT_S * 1e6)))


def exit_frame(border_sums, totals, thr: float = 0.005, start: int = 0) -> int:
    """First frame >= start with border/total > thr; len(totals) if the spray never reaches the border."""
    b = np.asarray(border_sums, dtype=float)
    t = np.asarray(totals, dtype=float)
    for k in range(start, len(t)):
        if t[k] > 0 and b[k] / t[k] > thr:
            return k
    return len(t)


def border_mask(shape: tuple[int, int], band: int = 5) -> np.ndarray:
    """Left, right and bottom ``band`` pixels. The top is the nozzle side and is excluded."""
    m = np.zeros(shape, dtype=bool)
    m[:, :band] = True
    m[:, -band:] = True
    m[-band:, :] = True
    return m
