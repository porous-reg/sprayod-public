"""PO1 consistency validation: experimental DBI spray cines scored against injected mass.

Design: spec commit b8db9e4 (docs/preregistration/ (redacted copy)).
This module holds constants only.
"""
from __future__ import annotations

from pathlib import Path

CINE_ROOT = Path(r"<PO1_DATA_ROOT>\8.PLV&Vapor Distribution\Extinction_cine")
LVM_ROOT = Path(r"<RATE_DATA_ROOT>\Preprocessed\417")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "po1_mass"

SMD_UM = {100: 15.13, 200: 11.35, 300: 10.55}  # um, by rail pressure (bar)
HA_DEG = 2.3  # value of the one run (46e00e2). Erratum 2026-12-04: the diffuser HALF-angle is 4.6 deg; 2.3 was wrong. Kept so the code matches the run.
N_EQ = 4.8
PIXEL_AREA_MM2 = 0.035299
DT_S = 1.0 / 17000.0  # frame period, s (58.82 us)
VIEWS = tuple(range(0, 100, 10))  # DEG000 .. DEG090
REPEATS = (1, 2, 3, 4, 5)
PRIMARY = {"case": 2, "pressures": (100, 200, 300)}
SPEC_COMMIT = "b8db9e4"
