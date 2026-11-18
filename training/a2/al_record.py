"""Append one finished AL web run to training/results/a2/al_runs.json.

    python -m training.a2.al_record A101 1 1 '{"sim_id": 2423, "measured_od": [...], "measured_od_roi1mm": [...], "I0": 124.9}'
                                    cond rng batch

Same as training/v2c/record.py with conditions from training/a2/al_batch{batch}.csv. Both
extractions are required (8 values each); measured_od_roi1mm (central 1 mm ROI) is the training
value. Every stored run carries "set": "AL" and "batch": N.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from training.v2b import record as _v2b

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "a2" / "al_runs.json"
SET = "AL"


def batch_csv(batch: int) -> Path:
    return Path(__file__).with_name(f"al_batch{batch}.csv")


def record(cond: str, rng: int, run: dict, batch: int, runs_path: Path = RUNS, conds_path: Path | None = None) -> int:
    """Append the run; returns the new total. Raises SystemExit on bad input or a duplicate."""
    for key in ("measured_od_roi1mm", "measured_od"):
        if len(run.get(key, [])) != 8:
            raise SystemExit(f"{key} must have 8 values (AL needs measured_od_roi1mm and measured_od)")
    note = "central 1.0x1.0 mm ROI (measured_od_roi1mm, primary); measured_od = central 60 % ROI"
    return _v2b.record(cond, rng, {"extraction": note, **run, "set": SET, "batch": int(batch)},
                       runs_path=runs_path, conds_path=conds_path or batch_csv(batch))


def main(cond: str, rng: int, batch: int, run_json: str) -> None:
    n = record(cond, rng, json.loads(run_json), batch)
    print(f"recorded {cond} Range{rng} (total {n})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
