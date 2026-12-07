"""Append one finished V2e web run to training/results/v2e/v2e_runs.json.

    python -m training.v2e.record E03 1 '{"sim_id": 2807, "measured_od": [...], "measured_od_roi1mm": [...], "I0": 124.9}'

Same as training/v2d/record.py, with conditions from v2e_conditions.csv (E01-E24).
Both extractions are required (8 values each): measured_od_roi1mm (central 1 mm ROI, primary)
and measured_od (60 % ROI). Every stored run carries "set": "V2e".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from training.v2b import record as _v2b

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2e" / "v2e_runs.json"
CONDS = Path(__file__).with_name("v2e_conditions.csv")
SET = "V2e"


def record(cond: str, rng: int, run: dict, runs_path: Path = RUNS, conds_path: Path = CONDS) -> int:
    """Append the run; returns the new total. Raises SystemExit on bad input or a duplicate."""
    for key in ("measured_od_roi1mm", "measured_od"):
        if len(run.get(key, [])) != 8:
            raise SystemExit(f"{key} must have 8 values (V2e needs measured_od_roi1mm and measured_od)")
    return _v2b.record(cond, rng, {**run, "set": SET}, runs_path=runs_path, conds_path=conds_path)


def record_many(items: list[dict], runs_path: Path = RUNS, conds_path: Path = CONDS) -> int:
    """items: [{"cond": "E01", "range": 1, **run}, ...]; appended one by one (duplicates refused)."""
    n = 0
    for it in items:
        run = {k: v for k, v in it.items() if k not in ("cond", "range")}
        n = record(it["cond"], int(it["range"]), run, runs_path, conds_path)
    return n


def main(argv: list[str]) -> None:
    if len(argv) == 2 and argv[0] == "--many":
        n = record_many(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        print(f"recorded {argv[1]} (total {n})")
        return
    n = record(argv[0], int(argv[1]), json.loads(argv[2]))
    print(f"recorded {argv[0]} Range{argv[1]} (total {n})")


if __name__ == "__main__":
    main(sys.argv[1:])
