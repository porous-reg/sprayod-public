"""Headless self-test: run compute + export on a built-in synthetic PLVF stack.

Used by `sprayod-gui --self-test OUT_DIR` to check an installed or frozen
build without a window. The result goes to OUT_DIR/selftest.json, because the
windowed exe has no console.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

# PLVF [mm] that gives tau about 0.2-3 at d = 7 um (PLVF ~ tau * 2d / (3 Q), Q ~ 1.985)
PLVF_LO, PLVF_HI = 0.0005, 0.007
SHAPE = (4, 32, 32)


def synthetic_plvf() -> np.ndarray:
    """Deterministic smooth ramp, SYNTHETIC - not measurement data."""
    n = int(np.prod(SHAPE))
    return np.linspace(PLVF_LO, PLVF_HI, n, dtype=np.float32).reshape(SHAPE)


def tau_sha256(tau: np.ndarray) -> str:
    """SHA-256 of the exact float32 tau_true bytes (little-endian, C order)."""
    arr = np.ascontiguousarray(tau, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def run(out_dir: Path) -> dict:
    from sprayod.pipeline import RunParams, compute, export

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = out_dir / "input"
    inp.mkdir(exist_ok=True)
    src = inp / "synthetic_plvf.npz"
    np.savez(src, plvf=synthetic_plvf())

    params = RunParams(
        input_type="plvf", input=src, key="plvf", plvf_unit="mm", q_ext="auto",
        half_angle=10.0, diameter=7.0, focal=135.0, fnumber=2.8, distance=1230.0,
    )
    output = compute(params)
    rep = export(output, out_dir / "result", "npz")
    result = {
        "tau_true_sha256": tau_sha256(output.result.tau_true),
        "n_eq": float(output.camera.n_eq),
        "flag_fraction": float(output.result.flag_fraction),
        "files": sorted(p.relative_to(out_dir).as_posix() for p in rep.files),
    }
    (out_dir / "selftest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
