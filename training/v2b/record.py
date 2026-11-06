"""Append one finished V2b web run to training/results/v2b/v2b_runs.json.

    python -m training.v2b.record B03 1 '{"sim_id": 2423, "executionDate": "...", "measured_od": [...], "I0": 124.9}'

Same as training/v2/record.py, with conditions from v2b_conditions.csv (B01-B24).
The run JSON may also hold "measured_od_roi1mm" (8 values, central 1.0 x 1.0 mm ROI,
Step 2 extraction check); it is stored as given.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from training.v2.record import EXTRACTION, TEMPLATE, TRUE_OD

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2b" / "v2b_runs.json"
CONDS = Path(__file__).with_name("v2b_conditions.csv")


def record(cond: str, rng: int, run: dict, runs_path: Path = RUNS, conds_path: Path = CONDS) -> int:
    """Append the run; returns the new total. Raises SystemExit on bad input or a duplicate."""
    rows = [r for r in csv.DictReader(Path(conds_path).open(encoding="utf-8")) if r["cond"] == cond]
    if not rows:
        raise SystemExit(f"unknown condition {cond}")
    if rng not in TEMPLATE:
        raise SystemExit("range must be 1 or 2")
    c = rows[0]
    if len(run.get("measured_od", [])) != 8:
        raise SystemExit("measured_od must have 8 values")
    if "measured_od_roi1mm" in run and len(run["measured_od_roi1mm"]) != 8:
        raise SystemExit("measured_od_roi1mm must have 8 values")
    runs_path = Path(runs_path)
    recs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    if any(r["cond"] == cond and r["range"] == rng for r in recs):
        raise SystemExit(f"{cond} Range{rng} is already recorded")
    recs.append({
        "cond": cond, "half_angle_deg": float(c["half_angle_deg"]), "f_stop": float(c["f_stop"]),
        "lens_diam_mm": float(c["lens_diam_mm"]), "diameter_um": float(c["diameter_um"]),
        "nb_photon_million": 10000, "extraction": EXTRACTION, "range": rng,
        "template_id": TEMPLATE[rng], "name": c[f"name_range{rng}"], "true_od": TRUE_OD[rng], **run,
    })
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs_path.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    return len(recs)


def main(cond: str, rng: int, run_json: str) -> None:
    n = record(cond, rng, json.loads(run_json))
    print(f"recorded {cond} Range{rng} (total {n})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
