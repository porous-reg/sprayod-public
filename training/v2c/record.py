"""Append one finished V2c web run to training/results/v2c/v2c_runs.json.

    python -m training.v2c.record C03 1 '{"sim_id": 2423, "measured_od": [...], "measured_od_roi1mm": [...], "I0": 124.9}'

Same as training/v2b/record.py, with conditions from v2c_conditions.csv (C01-C24).
Both extractions are required (8 values each): measured_od_roi1mm (central 1 mm ROI, primary)
and measured_od (60 % ROI). Every stored run carries "set": "V2c".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from training.v2b import record as _v2b

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2c" / "v2c_runs.json"
CONDS = Path(__file__).with_name("v2c_conditions.csv")
SET = "V2c"


def record(cond: str, rng: int, run: dict, runs_path: Path = RUNS, conds_path: Path = CONDS) -> int:
    """Append the run; returns the new total. Raises SystemExit on bad input or a duplicate."""
    for key in ("measured_od_roi1mm", "measured_od"):
        if len(run.get(key, [])) != 8:
            raise SystemExit(f"{key} must have 8 values (V2c needs measured_od_roi1mm and measured_od)")
    return _v2b.record(cond, rng, {**run, "set": SET}, runs_path=runs_path, conds_path=conds_path)


def main(cond: str, rng: int, run_json: str) -> None:
    n = record(cond, rng, json.loads(run_json))
    print(f"recorded {cond} Range{rng} (total {n})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
