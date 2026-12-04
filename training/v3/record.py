"""Append one V3 web run (or a re-extracted z = 1230 mm reference) to v3_runs.json.

    python -m training.v3.record G1_z400 1 '{"sim_id": 2470, "executionDate": "...", "measured_od": [...], "I0": 600.1}'
    python -m training.v3.record ref G1 1 '{"sim_id": 123, "measured_od": [...], "I0": 600.1}'

Extraction is the V2 method; reference values are re-extracted from the web, not the CSV.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from training.v3.design import F_SIM, GRID, Z_SIM, grid_name

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "training" / "results" / "v3" / "v3_runs.json"
CONDS = Path(__file__).with_name("v3_conditions.csv")
TRUE_OD = {1: [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], 2: [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8]}
EXTRACTION = ("final_image_0_ymax (All photons), 5x5 voxel blocks, central 60% mean (no rounding), "
              "I0 = block[1][1] (OD 0 voxel), tau=ln(I0/I)")


def _row(key: str, rng: int) -> dict:
    if key in GRID:  # z = 1230 mm reference
        ha, f, d = GRID[key]
        return {"config": f"{key}_z1230", "group": key, "kind": "reference", "half_angle_deg": ha,
                "f_stop": f, "diameter_um": d, "z_mm": Z_SIM, "face_lens_mm": Z_SIM - 50,
                "lens_diam_mm": F_SIM / f, "name": grid_name(ha, f, d, rng)}
    c = next(r for r in csv.DictReader(CONDS.open(encoding="utf-8"))
             if r["config"] == key and int(r["range"]) == rng)
    return {"config": key, "group": c["group"], "kind": "config", "half_angle_deg": float(c["half_angle_deg"]),
            "f_stop": float(c["f_stop"]), "diameter_um": float(c["diameter_um"]), "z_mm": float(c["z_mm"]),
            "face_lens_mm": float(c["face_lens_mm"]), "lens_diam_mm": float(c["lens_diam_mm"]),
            "name": c["name"], "template_name": c["template_name"]}


def main(argv: list[str]) -> None:
    key, rng, run = (argv[1], int(argv[2]), argv[3]) if argv[0] == "ref" else (argv[0], int(argv[1]), argv[2])
    run = json.loads(run)
    if len(run["measured_od"]) != 8:
        raise SystemExit("measured_od must have 8 values")
    rec = {**_row(key, rng), "range": rng}
    recs = json.loads(RUNS.read_text(encoding="utf-8")) if RUNS.exists() else []
    if any(r.get("config") == rec["config"] and r["range"] == rng for r in recs):
        raise SystemExit(f"{rec['config']} Range{rng} is already recorded")
    recs.append({**rec, "nb_photon_million": 10000, "extraction": EXTRACTION, "true_od": TRUE_OD[rng], **run})
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    RUNS.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print(f"recorded {rec['config']} Range{rng} (total {len(recs)})")


if __name__ == "__main__":
    main(sys.argv[1:])
