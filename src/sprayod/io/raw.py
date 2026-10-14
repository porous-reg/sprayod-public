"""Raw images -> optical depth."""
from __future__ import annotations

import numpy as np


def od_from_raw(
    I: np.ndarray,
    I0: np.ndarray,
    dark: np.ndarray | float | None = None,
    roi: tuple[slice, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """tau = -ln((I - dark) / (I0 - dark)) (natural log), returns (tau, nan_mask).

    I: (n, H, W) (a 2-D image is one frame). I0: (H, W) broadcast to all
    frames, or (n, H, W). dark: scalar or (H, W), default 0.
    Pixel mode (roi=None): tau has shape (n, H, W).
    ROI mode: one tau per frame from the ratio of ROI means, shape (n,).
    Negative tau is kept (not clipped). Non-positive or non-finite
    numerator/denominator gives NaN with nan_mask True, never inf.
    """
    I = np.asarray(I, dtype=np.float64)
    if I.ndim == 2:
        I = I[None]
    num = I - (0.0 if dark is None else np.asarray(dark, dtype=np.float64))
    den = np.asarray(I0, dtype=np.float64) - (0.0 if dark is None else np.asarray(dark, dtype=np.float64))
    den = np.broadcast_to(den, num.shape)
    if roi is not None:
        num = num[(slice(None), *roi)].mean(axis=(1, 2))
        den = den[(slice(None), *roi)].mean(axis=(1, 2))
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
    tau = np.full(num.shape, np.nan)
    tau[ok] = -np.log(num[ok] / den[ok])
    return tau, ~ok
