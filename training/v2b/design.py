"""V2b off-grid validation design (judging set for the A1 model).

Same method as training/v2/design.py (Latin hypercube, values away from the
training grid), new seed 20261106, and every condition is also at least
HA 1.0 deg, F 0.1 or d 4 % away from EVERY V2 condition on at least one axis.
Names VAL2B_..., tags #DJSHS #Samyang #VAL. Criteria: criteria.json (fixed in
git before any run).

    python -m training.v2b.design     # writes training/v2b/v2b_conditions.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from training.v2 import design as v2
from training.v2.design import D_GAP_REL, D_GRID, F_GAP, F_GRID, F_SIM, HA_GAP, HA_GRID, N, _far, _lhs_axis

SEED = 20261106
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("v2b_conditions.csv")
CRITERIA = Path(__file__).with_name("criteria.json")


def _v2_conditions() -> list[tuple[float, float, float]]:
    with v2.OUT.open(newline="", encoding="utf-8") as fh:
        return [(float(r["half_angle_deg"]), float(r["f_stop"]), float(r["diameter_um"])) for r in csv.DictReader(fh)]


def _distinct_from_v2(h: float, f: float, d: float, old) -> bool:
    return all(abs(h - h0) >= HA_GAP or abs(f - f0) >= F_GAP or abs(d - d0) / d0 >= D_GAP_REL
               for h0, f0, d0 in old)


def design(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    old = _v2_conditions()
    for _ in range(1000):  # redraw the whole design (same rng stream) until no V2 clash
        ha = _lhs_axis(rng, 0.0, 30.0, lambda v: _far(round(v, 1), HA_GRID, HA_GAP))
        f = _lhs_axis(rng, 1.0, 8.0, lambda v: _far(round(v, 2), F_GRID, F_GAP))
        logd = _lhs_axis(rng, np.log(2.5), np.log(21.5),
                         lambda v: _far(round(float(np.exp(v)), 3), D_GRID, D_GAP_REL, rel=True))
        rows = []
        for k in range(N):
            h, fs, d = round(float(ha[k]), 1), round(float(f[k]), 2), round(float(np.exp(logd[k])), 3)
            rows.append({
                "cond": f"B{k + 1:02d}", "half_angle_deg": h, "f_stop": fs, "diameter_um": d,
                "lens_diam_mm": round(F_SIM / fs, 3),
                "name_range1": f"VAL2B_HA{h}_f{fs}_D{d}um_Range1",
                "name_range2": f"VAL2B_HA{h}_f{fs}_D{d}um_Range2",
            })
        if all(_distinct_from_v2(r["half_angle_deg"], r["f_stop"], r["diameter_um"], old) for r in rows):
            return rows
    raise RuntimeError("no V2b design distinct from V2")


def min_distances(rows: list[dict]) -> dict:
    """Smallest per-axis distance to the grid and to the V2 conditions (report only)."""
    old = _v2_conditions()
    return {
        "grid": {"ha": min(float(np.abs(HA_GRID - r["half_angle_deg"]).min()) for r in rows),
                 "f": min(float(np.abs(F_GRID - r["f_stop"]).min()) for r in rows),
                 "d_rel": min(float((np.abs(D_GRID - r["diameter_um"]) / D_GRID).min()) for r in rows)},
        "v2": {"ha": min(abs(r["half_angle_deg"] - h) for r in rows for h, _, _ in old),
               "f": min(abs(r["f_stop"] - f) for r in rows for _, f, _ in old),
               "d_rel": min(abs(r["diameter_um"] - d) / d for r in rows for _, _, d in old)},
    }


def main() -> None:
    rows = design()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(min_distances(rows))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
