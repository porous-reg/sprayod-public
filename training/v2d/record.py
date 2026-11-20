"""Append one finished V2d web run to training/results/v2d/v2d_runs.json.

    python -m training.v2d.record D03 1 '{"sim_id": 2423, "measured_od": [...], "measured_od_roi1mm": [...], "I0": 124.9}'

Same as training/v2c/record.py, with conditions from v2d_conditions.csv (D01-D24).
Both extractions are required (8 values each): measured_od_roi1mm (central 1 mm ROI, primary)
and measured_od (60 % ROI). Every stored run carries "set": "V2d".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from training.v2b import record as _v2b

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2d" / "v2d_runs.json"
CONDS = Path(__file__).with_name("v2d_conditions.csv")
SET = "V2d"


def record(cond: str, rng: int, run: dict, runs_path: Path = RUNS, conds_path: Path = CONDS) -> int:
    """Append the run; returns the new total. Raises SystemExit on bad input or a duplicate."""
    for key in ("measured_od_roi1mm", "measured_od"):
        if len(run.get(key, [])) != 8:
            raise SystemExit(f"{key} must have 8 values (V2d needs measured_od_roi1mm and measured_od)")
    return _v2b.record(cond, rng, {**run, "set": SET}, runs_path=runs_path, conds_path=conds_path)


def main(cond: str, rng: int, run_json: str) -> None:
    n = record(cond, rng, json.loads(run_json))
    print(f"recorded {cond} Range{rng} (total {n})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
