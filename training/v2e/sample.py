"""V2e off-grid hold-out design: test of the ID 470-corrected a2_mlp model (2026-12-04).

Same method as training/v2d/sample.py, new seed 20261204. Every condition is also at least HA 1.0 deg, F 0.1 or
d 4 % away from every V2, V2b, V2c, V2d, AL and check_20261204 condition on at least one axis (conditions files
only; no results of V2c or V2d are read). Cond ids E01-E24, names VAL2E_..., templates 710 / 1824,
extraction as V2d (1 mm ROI primary). Protocol: protocol.json (committed before any run).

    python -m training.v2e.sample     # writes training/v2e/v2e_conditions.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from training.v2.design import D_GAP_REL, D_GRID, F_GAP, F_GRID, F_SIM, HA_GAP, HA_GRID, N, _far, _lhs_axis
from training.v2b.design import _distinct_from_v2
from training.v2d.sample import _read, earlier_conditions

SEED = 20261204
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("v2e_conditions.csv")
V2D_CSV = ROOT / "training" / "v2d" / "v2d_conditions.csv"
CHECK_CSV = ROOT / "training" / "check_20261204" / "conditions.csv"


def design(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    old = earlier_conditions() + _read(V2D_CSV) + _read(CHECK_CSV)
    for _ in range(1000):
        ha = _lhs_axis(rng, 0.0, 30.0, lambda v: _far(round(v, 1), HA_GRID, HA_GAP))
        f = _lhs_axis(rng, 1.0, 8.0, lambda v: _far(round(v, 2), F_GRID, F_GAP))
        logd = _lhs_axis(rng, np.log(2.5), np.log(21.5),
                         lambda v: _far(round(float(np.exp(v)), 3), D_GRID, D_GAP_REL, rel=True))
        rows = []
        for k in range(N):
            h, fs, d = round(float(ha[k]), 1), round(float(f[k]), 2), round(float(np.exp(logd[k])), 3)
            rows.append({"cond": f"E{k + 1:02d}", "half_angle_deg": h, "f_stop": fs, "diameter_um": d,
                         "lens_diam_mm": round(F_SIM / fs, 3),
                         "name_range1": f"VAL2E_HA{h:.1f}_f{fs}_D{d}um_Range1",
                         "name_range2": f"VAL2E_HA{h:.1f}_f{fs}_D{d}um_Range2"})
        if all(_distinct_from_v2(r["half_angle_deg"], r["f_stop"], r["diameter_um"], old) for r in rows):
            return rows
    raise RuntimeError("no V2e design distinct from earlier sets")


def main() -> None:
    rows = design()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["cond"], r["half_angle_deg"], r["f_stop"], r["diameter_um"], r["lens_diam_mm"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
