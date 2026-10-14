"""Raw images -> optical depth."""
from __future__ import annotations

import numpy as np

CHUNK_FRAMES = 16  # frames processed at a time (bounds the temporary memory)


def _per_frame(a, n: int, hw: tuple[int, int], name: str):
    """Return a function chunk_slice -> array that broadcasts against I[chunk_slice].

    ``a`` is a scalar, (H, W), (1, H, W) or (n, H, W). Other shapes raise a
    ValueError that names the argument.
    """
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 0:
        return lambda s: a
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2 and a.shape == hw:
        return lambda s: a
    if a.ndim == 3 and a.shape == (n, *hw):
        return lambda s: a[s]
    raise ValueError(
        f"{name} shape {a.shape} does not match the input images: expected {hw}, (1, {hw[0]}, {hw[1]}) "
        f"or ({n}, {hw[0]}, {hw[1]})"
    )


def od_from_raw(
    I: np.ndarray,
    I0: np.ndarray,
    dark: np.ndarray | float | None = None,
    roi: tuple[slice, slice] | None = None,
    chunk_frames: int = CHUNK_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """tau = -ln((I - dark) / (I0 - dark)) (natural log), returns (tau, nan_mask).

    I: (n, H, W) (a 2-D image is one frame). I0: (H, W) broadcast to all
    frames, or (n, H, W). dark: scalar, (H, W) or (n, H, W), default 0.
    Pixel mode (roi=None): tau has shape (n, H, W).
    ROI mode: one tau per frame from the ratio of ROI means, shape (n,).
    tau is float32. The frames are processed ``chunk_frames`` at a time and
    written straight into the output, so the extra memory is about one chunk.
    Negative tau is kept (not clipped). Non-positive or non-finite
    numerator/denominator gives NaN with nan_mask True, never inf.
    """
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be >= 1")
    I = np.asarray(I)
    if I.ndim == 2:
        I = I[None]
    if I.ndim != 3:
        raise ValueError(f"raw images must be 2-D or 3-D (frames, H, W), got shape {I.shape}")
    n, hw = I.shape[0], I.shape[1:]
    i0_at = _per_frame(I0, n, hw, "I0")
    dark_at = _per_frame(0.0 if dark is None else dark, n, hw, "dark")

    out_shape = (n,) if roi is not None else I.shape
    tau = np.full(out_shape, np.nan, dtype=np.float32)
    bad = np.ones(out_shape, dtype=bool)
    for s0 in range(0, n, chunk_frames):
        s = slice(s0, s0 + chunk_frames)
        k = len(range(*s.indices(n)))
        d = dark_at(s)
        num = I[s].astype(np.float32)  # copy of one chunk only
        num -= d
        den = np.broadcast_to(i0_at(s) - d, (k, *hw))
        if roi is not None:
            num = num[(slice(None), *roi)].mean(axis=(1, 2), dtype=np.float64)
            den = den[(slice(None), *roi)].mean(axis=(1, 2), dtype=np.float64)
        ok = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
        np.divide(num, den, out=num, where=ok)
        t = tau[s]
        np.log(num, out=t, where=ok, casting="same_kind")
        np.negative(t, out=t, where=ok)
        bad[s] = ~ok
    return tau, bad
