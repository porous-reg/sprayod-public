"""V3 collection-angle equivalence design: 5 grid conditions x 4 distances -> 40 web runs.

Spec docs/superpowers/specs/2026-11-04-v3-collection-angle-validation-design.md section 2.
Each run copies the grid simulation of the same (half-angle, F, d) and Range, then sets
detection.json lensPlane = z', faceLens = z' - 50 and lensDiam[0..4] = (135/F) z'/1230,
so theta_c = atan(D/2z) is unchanged. The Fourier filter (lensDiam[5] = 28.125) stays.

    python -m training.v3.design      # writes training/v3/v3_conditions.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

F_SIM, Z_SIM, FACE_GAP = 135.0, 1230.0, 50.0
DISTANCES = (400, 800, 2000, 3000)
GRID = {"G1": (0, 1.0, 8.549), "G2": (10, 2.0, 2.5), "G3": (15, 4.0, 21.5),
        "G4": (25, 1.5, 4.623), "G5": (30, 8.0, 11.626)}
OUT = Path(__file__).with_name("v3_conditions.csv")


def grid_name(ha: int, f: float, d: float, rng: int) -> str:
    return f"HA{ha}_f{f:.1f}_D{d:g}um_Range{rng}"


def rows() -> list[dict]:
    out = []
    for g, (ha, f, d) in GRID.items():
        for z in DISTANCES:
            for rng in (1, 2):
                out.append({
                    "config": f"{g}_z{z}", "group": g, "range": rng, "half_angle_deg": ha, "f_stop": f,
                    "diameter_um": d, "z_mm": z, "face_lens_mm": z - FACE_GAP,
                    "lens_diam_mm": round(F_SIM / f * z / Z_SIM, 4),
                    "template_name": grid_name(ha, f, d, rng),
                    "name": f"VAL3_{grid_name(ha, f, d, rng).replace('_Range', f'_z{z}_Range')}",
                })
    return out


def main() -> None:
    r = rows()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)
    print(f"wrote {OUT} ({len(r)} runs)")


if __name__ == "__main__":
    main()
