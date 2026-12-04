"""417 injection-rate (.lvm) reader and effective injection width.

File layout (<RATE_DATA_ROOT>/PROCESSING_GUIDE.md, bosch_preprocessing.py):
11 tab-separated columns; col 0 = time (s); cols 8/9 = header label/value in rows 0-4
(Start1, Start2, S.Speed, A/C, int K dt (mg)); col 10 = mass flow K (mg/ms).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import LVM_ROOT

# bosch_preprocessing.py:766: `mass_mg = np.trapz(K[:last_idx+1], t[:last_idx+1])`
# with K in mg/ms and t in s. The header value therefore equals trapz(K, t) with factor 1.
INTEGRAL_FACTOR = 1.0
ROI_TOL = 0.02  # relative match tolerance between factor * integral and the header value
_LABEL_COL, _VALUE_COL = 8, 9
_META_COLS = (0, _LABEL_COL, _VALUE_COL)  # time and header columns are never ROI candidates
_DURATION_DIR = {200: 500, 300: 450}  # command duration (us) of the injection folder
_INTERP = {100: (750, 800, 780)}  # (lower folder, upper folder, target duration), us


def read_lvm(path) -> tuple[dict[str, float], np.ndarray]:
    """Return ({label: value} from rows 0-4 of cols 8/9, numeric data (n, k) with col 8 = 0)."""
    df = pd.read_csv(path, sep="\t", header=None, dtype={_LABEL_COL: str}, keep_default_na=False,
                     encoding="utf-8")
    header = {}
    for lab, val in zip(df[_LABEL_COL].iloc[:5], df[_VALUE_COL].iloc[:5]):
        if str(lab).strip():
            header[str(lab).strip()] = float(val)
    df[_LABEL_COL] = 0.0
    return header, df.to_numpy(dtype=float)


def _header_integral(header: dict[str, float]) -> float:
    for k, v in header.items():
        if "Kdt" in k:
            return v
    raise ValueError(f"no integral (Kdt) entry in header: {list(header)}")


def roi_column(header: dict[str, float], data: np.ndarray) -> int:
    """Column whose factor * trapz(col, time) matches the header integral within 2 %."""
    target = _header_integral(header)
    t = data[:, 0]
    hits = []
    for c in range(1, data.shape[1]):
        if c in _META_COLS:
            continue
        val = INTEGRAL_FACTOR * float(np.trapezoid(data[:, c], t))
        if target != 0 and abs(val - target) <= ROI_TOL * abs(target):
            hits.append(c)
    if len(hits) != 1:
        raise ValueError(f"ROI column ambiguous or missing: matches {hits} for header integral {target}")
    return hits[0]


def _mean_curve(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Shot-mean ROI curve on a common 1 us grid (s, mg/ms)."""
    curves = []
    for p in paths:
        header, data = read_lvm(p)
        curves.append((data[:, 0], data[:, roi_column(header, data)]))
    t0 = max(t[0] for t, _ in curves)
    t1 = min(t[-1] for t, _ in curves)
    grid = np.arange(t0, t1, 1e-6)
    return grid, np.mean([np.interp(grid, t, y) for t, y in curves], axis=0)


def injection_width_us(paths: list[Path], frac: float = 0.02) -> float:
    """Length (us) of the interval where the shot-mean ROI curve exceeds frac * max."""
    grid, mean = _mean_curve(paths)
    above = np.flatnonzero(mean > frac * mean.max())
    return float((above[-1] - above[0] + 1) * 1e6 * (grid[1] - grid[0]))


def cumulative_roi(paths: list[Path], frac: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """(t_rel in s, cumulative injected mass normalised to 1 at the end).

    t_rel = 0 at the ROI start (first sample of the shot-mean curve above frac * max).
    """
    grid, mean = _mean_curve(paths)
    i0 = int(np.flatnonzero(mean > frac * mean.max())[0])
    t = grid[i0:] - grid[i0]
    y = mean[i0:]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    return t, cum / cum[-1]


def _folder_width(p_bar: int, dur_us: int) -> float:
    paths = sorted((LVM_ROOT / f"{p_bar}bar" / f"{dur_us}us").glob("Data_*.lvm"))
    if not paths:
        raise FileNotFoundError(f"no .lvm files in {LVM_ROOT / f'{p_bar}bar' / f'{dur_us}us'}")
    return injection_width_us(paths)


def width_for(p_bar: int) -> float:
    """Injection width (us): 200 bar -> 500 us folder, 300 bar -> 450 us folder,
    100 bar -> linear interpolation of the 750 and 800 us folders to 780 us."""
    if p_bar in _DURATION_DIR:
        return _folder_width(p_bar, _DURATION_DIR[p_bar])
    if p_bar in _INTERP:
        lo, hi, target = _INTERP[p_bar]
        w_lo, w_hi = _folder_width(p_bar, lo), _folder_width(p_bar, hi)
        return w_lo + (target - lo) / (hi - lo) * (w_hi - w_lo)
    raise ValueError(f"no injection width defined for {p_bar} bar")


def _folder_cumulative(p_bar: int, dur_us: int) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted((LVM_ROOT / f"{p_bar}bar" / f"{dur_us}us").glob("Data_*.lvm"))
    if not paths:
        raise FileNotFoundError(f"no .lvm files in {LVM_ROOT / f'{p_bar}bar' / f'{dur_us}us'}")
    return cumulative_roi(paths)


def cumulative_at(p_bar: int, t_rel_s) -> np.ndarray:
    """Normalised cumulative ROI mass at times since the ROI start (0 before, 1 after the end).

    100 bar blends the 750 and 800 us cumulative curves with the weights that give 780 us
    (the same rule as width_for).
    """
    t_rel_s = np.asarray(t_rel_s, dtype=float)

    def at(dur):
        t, c = _folder_cumulative(p_bar, dur)
        return np.interp(t_rel_s, t, c, left=0.0, right=float(c[-1]))

    if p_bar in _DURATION_DIR:
        return at(_DURATION_DIR[p_bar])
    if p_bar in _INTERP:
        lo, hi, target = _INTERP[p_bar]
        w = (target - lo) / (hi - lo)
        return (1 - w) * at(lo) + w * at(hi)
    raise ValueError(f"no injection width defined for {p_bar} bar")
