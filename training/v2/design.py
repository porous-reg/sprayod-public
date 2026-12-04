"""V2 off-grid validation design: 24 Latin-hypercube conditions -> 48 web simulations.

Spec section 4: half-angle 0-30 deg, F-stop 1-8, droplet diameter 2.5-21.5 um
(log-uniform); avoid the training grid values. Each condition is two web
simulations (Range1: OD 0.5-4, Range2: OD 4.5-8), named VAL_..., tagged
#DJSHS #Samyang #VAL, never used for training.

    python -m training.v2.design      # writes training/v2/v2_conditions.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SEED = 20261102
N = 24
HA_GRID = np.arange(0, 31, 5.0)
F_GRID = np.arange(1.0, 8.01, 0.5)
D_GRID = np.array([2.5, 3.4, 4.623, 6.287, 8.549, 11.626, 15.81, 21.5])
HA_GAP, F_GAP, D_GAP_REL = 1.0, 0.1, 0.04  # minimum distance from the grid
F_SIM, LENS_FOURIER = 135.0, 28.125  # lens diameter = 135 / F (detections 0-4); Fourier filter unchanged
OUT = Path(__file__).with_name("v2_conditions.csv")


def _far(x: float, grid: np.ndarray, gap: float, rel: bool = False) -> bool:
    dist = np.abs(grid - x) / (grid if rel else 1.0)
    return bool(dist.min() >= gap)


def _lhs_axis(rng: np.random.Generator, lo: float, hi: float, ok) -> np.ndarray:
    """One stratified value per stratum (redrawn inside the stratum until ok), then shuffled."""
    edges = np.linspace(lo, hi, N + 1)
    vals = []
    for a, b in zip(edges[:-1], edges[1:]):
        for _ in range(1000):
            v = rng.uniform(a, b)
            if ok(v):
                break
        else:
            raise RuntimeError(f"no off-grid value in stratum [{a}, {b}]")
        vals.append(v)
    return rng.permutation(vals)


def design(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    ha = _lhs_axis(rng, 0.0, 30.0, lambda v: _far(round(v, 1), HA_GRID, HA_GAP))
    f = _lhs_axis(rng, 1.0, 8.0, lambda v: _far(round(v, 2), F_GRID, F_GAP))
    logd = _lhs_axis(rng, np.log(2.5), np.log(21.5),
                     lambda v: _far(round(float(np.exp(v)), 3), D_GRID, D_GAP_REL, rel=True))
    rows = []
    for k in range(N):
        h, fs, d = round(float(ha[k]), 1), round(float(f[k]), 2), round(float(np.exp(logd[k])), 3)
        rows.append({
            "cond": f"V{k + 1:02d}", "half_angle_deg": h, "f_stop": fs, "diameter_um": d,
            "lens_diam_mm": round(F_SIM / fs, 3),
            "name_range1": f"VAL_HA{h}_f{fs}_D{d}um_Range1",
            "name_range2": f"VAL_HA{h}_f{fs}_D{d}um_Range2",
        })
    return rows


def main() -> None:
    rows = design()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
