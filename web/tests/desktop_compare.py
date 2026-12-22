"""Compare tau_true from Pyodide (raw float32 dumps from equivalence.mjs) with desktop CPython.

Usage: python web/tests/desktop_compare.py DUMP_DIR TOL
DUMP_DIR holds <name>.f32 files (little-endian float32, C order) for "g2_lens" and "selftest".
Prints one JSON line per sample and exits 1 if any max |diff| > TOL.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sprayod.gui.selftest import synthetic_plvf  # noqa: E402
from sprayod.pipeline import RunParams, compute  # noqa: E402

G2 = ROOT / "examples" / "g2_plvf" / "iso_octane_G2_PLVF_4frames.npz"
COMMON = dict(input_type="plvf", key="plvf", plvf_unit="mm", q_ext="auto", half_angle=10.0, diameter=7.0,
              focal=135.0, fnumber=2.8, distance=1230.0)


def desktop(name: str, tmp: Path) -> np.ndarray:
    if name == "g2_lens":
        src = G2
    else:
        src = tmp / "synthetic_plvf.npz"
        np.savez(src, plvf=synthetic_plvf())
    return compute(RunParams(input=src, **COMMON)).result.tau_true


def main() -> int:
    dump, tol = Path(sys.argv[1]), float(sys.argv[2])
    bad = False
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("g2_lens", "selftest"):
            ref = desktop(name, Path(tmp))
            web = np.fromfile(dump / f"{name}.f32", dtype="<f4")
            if web.size != ref.size:
                print(json.dumps({"sample": name, "error": f"size {web.size} != {ref.size}"}))
                bad = True
                continue
            web = web.reshape(ref.shape)
            d = np.abs(web.astype(np.float64) - ref.astype(np.float64))
            row = {"sample": name, "shape": list(ref.shape), "max_abs_diff": float(np.nanmax(d)),
                   "n_diff": int(np.count_nonzero(d)), "nan_match": bool(np.array_equal(np.isnan(web), np.isnan(ref))),
                   "bit_exact": bool(web.tobytes() == np.ascontiguousarray(ref, "<f4").tobytes())}
            row["ok"] = bool(row["nan_match"] and row["max_abs_diff"] <= tol)
            bad |= not row["ok"]
            print(json.dumps(row))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
