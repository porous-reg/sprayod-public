"""V2c off-grid hold-out design (judging set for the A2 work, sealed from model selection).

Same method as training/v2b/design.py (Latin hypercube away from the training grid), new seed
20261117, and every condition is also at least HA 1.0 deg, F 0.1 or d 4 % away from EVERY V2 and
V2b condition on at least one axis. Cond ids C01-C24, names VAL2C_..., tags #DJSHS #Samyang #VAL.
Criteria: criteria.json (committed before any run).

    python -m training.v2c.design     # writes training/v2c/v2c_conditions.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from training.v2 import design as v2
from training.v2.design import D_GAP_REL, D_GRID, F_GAP, F_GRID, F_SIM, HA_GAP, HA_GRID, N, _far, _lhs_axis
from training.v2b import design as v2b
from training.v2b.design import _distinct_from_v2

SEED = 20261117
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("v2c_conditions.csv")
CRITERIA = Path(__file__).with_name("criteria.json")


def _read(path: Path) -> list[tuple[float, float, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [(float(r["half_angle_deg"]), float(r["f_stop"]), float(r["diameter_um"])) for r in csv.DictReader(fh)]


def _earlier_conditions() -> list[tuple[float, float, float]]:
    return _read(v2.OUT) + _read(v2b.OUT)


def design(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    old = _earlier_conditions()
    for _ in range(1000):  # redraw the whole design (same rng stream) until no V2/V2b clash
        ha = _lhs_axis(rng, 0.0, 30.0, lambda v: _far(round(v, 1), HA_GRID, HA_GAP))
        f = _lhs_axis(rng, 1.0, 8.0, lambda v: _far(round(v, 2), F_GRID, F_GAP))
        logd = _lhs_axis(rng, np.log(2.5), np.log(21.5),
                         lambda v: _far(round(float(np.exp(v)), 3), D_GRID, D_GAP_REL, rel=True))
        rows = []
        for k in range(N):
            h, fs, d = round(float(ha[k]), 1), round(float(f[k]), 2), round(float(np.exp(logd[k])), 3)
            rows.append({
                "cond": f"C{k + 1:02d}", "half_angle_deg": h, "f_stop": fs, "diameter_um": d,
                "lens_diam_mm": round(F_SIM / fs, 3),
                "name_range1": f"VAL2C_HA{h}_f{fs}_D{d}um_Range1",
                "name_range2": f"VAL2C_HA{h}_f{fs}_D{d}um_Range2",
            })
        if all(_distinct_from_v2(r["half_angle_deg"], r["f_stop"], r["diameter_um"], old) for r in rows):
            return rows
    raise RuntimeError("no V2c design distinct from V2 and V2b")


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
