"""Append one finished V2 web run to training/results/v2/v2_runs.json.

    python -m training.v2.record V03 1 '{"sim_id": 2423, "executionDate": "...", "measured_od": [...], "I0": 124.9}'

Condition values come from v2_conditions.csv; the run JSON comes from the
browser extraction (final_image_0_ymax, 5x5 blocks, central 60 %, I0 = OD-0 voxel).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v2" / "v2_runs.json"
CONDS = Path(__file__).with_name("v2_conditions.csv")
TEMPLATE = {1: 710, 2: 1824}
TRUE_OD = {1: [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], 2: [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8]}
EXTRACTION = ("final_image_0_ymax (All photons), 5x5 voxel blocks, central 60% mean (no rounding), "
              "I0 = block[1][1] (OD 0 voxel), tau=ln(I0/I)")


def main(cond: str, rng: int, run_json: str) -> None:
    c = next(r for r in csv.DictReader(CONDS.open(encoding="utf-8")) if r["cond"] == cond)
    run = json.loads(run_json)
    if len(run["measured_od"]) != 8:
        raise SystemExit("measured_od must have 8 values")
    recs = json.loads(RUNS.read_text(encoding="utf-8")) if RUNS.exists() else []
    if any(r["cond"] == cond and r["range"] == rng for r in recs):
        raise SystemExit(f"{cond} Range{rng} is already recorded")
    recs.append({
        "cond": cond, "half_angle_deg": float(c["half_angle_deg"]), "f_stop": float(c["f_stop"]),
        "lens_diam_mm": float(c["lens_diam_mm"]), "diameter_um": float(c["diameter_um"]),
        "nb_photon_million": 10000, "extraction": EXTRACTION, "range": rng,
        "template_id": TEMPLATE[rng], "name": c[f"name_range{rng}"], "true_od": TRUE_OD[rng], **run,
    })
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    RUNS.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print(f"recorded {cond} Range{rng} (total {len(recs)})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
