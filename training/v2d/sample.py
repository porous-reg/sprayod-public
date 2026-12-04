"""V2d off-grid hold-out design (SOTA comparison set for the A2 MLP residual engine).

Same method as training/v2c/design.py (Latin hypercube away from the training grid, V2b distinctness gaps),
new seed 20261120. Every condition is also at least HA 1.0 deg, F 0.1 or d 4 % away from EVERY V2, V2b, V2c and
AL (al_batch1-3.csv) condition on at least one axis. Cond ids D01-D24, names VAL2D_..., same template/extraction.
Protocol: protocol.json (committed before any run).

    python -m training.v2d.sample     # writes training/v2d/v2d_conditions.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from training.v2 import design as v2
from training.v2.design import D_GAP_REL, D_GRID, F_GAP, F_GRID, F_SIM, HA_GAP, HA_GRID, N, _far, _lhs_axis
from training.v2b import design as v2b
from training.v2b.design import _distinct_from_v2

V2C_CSV = Path(__file__).resolve().parents[1] / "v2c" / "v2c_conditions.csv"

SEED = 20261120
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("v2d_conditions.csv")
PROTOCOL = Path(__file__).with_name("protocol.json")
V2_RUNS = ROOT / "training" / "results" / "v2" / "v2_runs.json"
AL_FILES = [ROOT / "training" / "a2" / f"al_batch{i}.csv" for i in (1, 2, 3)]


def _read(path: Path) -> list[tuple[float, float, float]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [(float(r["half_angle_deg"]), float(r["f_stop"]), float(r["diameter_um"])) for r in csv.DictReader(fh)]


def earlier_conditions() -> list[tuple[float, float, float]]:
    """All V2, V2b, V2c and AL conditions (grid is handled by the per-axis gaps)."""
    runs = json.loads(V2_RUNS.read_text(encoding="utf-8"))
    v2_runs = sorted({(r["half_angle_deg"], r["f_stop"], r["diameter_um"]) for r in runs})
    old = _read(v2.OUT) + v2_runs + _read(v2b.OUT) + _read(V2C_CSV)
    for p in AL_FILES:
        old += _read(p)
    return old


def design(seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    old = earlier_conditions()
    for _ in range(1000):  # redraw the whole design (same rng stream) until no clash
        ha = _lhs_axis(rng, 0.0, 30.0, lambda v: _far(round(v, 1), HA_GRID, HA_GAP))
        f = _lhs_axis(rng, 1.0, 8.0, lambda v: _far(round(v, 2), F_GRID, F_GAP))
        logd = _lhs_axis(rng, np.log(2.5), np.log(21.5),
                         lambda v: _far(round(float(np.exp(v)), 3), D_GRID, D_GAP_REL, rel=True))
        rows = []
        for k in range(N):
            h, fs, d = round(float(ha[k]), 1), round(float(f[k]), 2), round(float(np.exp(logd[k])), 3)
            rows.append({
                "cond": f"D{k + 1:02d}", "half_angle_deg": h, "f_stop": fs, "diameter_um": d,
                "lens_diam_mm": round(F_SIM / fs, 3),
                "name_range1": f"VAL2D_HA{h:.1f}_f{fs}_D{d}um_Range1",
                "name_range2": f"VAL2D_HA{h:.1f}_f{fs}_D{d}um_Range2",
            })
        if all(_distinct_from_v2(r["half_angle_deg"], r["f_stop"], r["diameter_um"], old) for r in rows):
            return rows
    raise RuntimeError("no V2d design distinct from V2, V2b, V2c and AL")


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
