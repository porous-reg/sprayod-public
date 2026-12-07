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

# Reference result of run() (sprayod 0.1.0, a2_mlp model: Nunes R + MLP residual ensemble, 2026-11-20). Computed on the
# Python 3.12 build environment only; the earlier LUT reference was the same on numpy 2.2.6 / 2.5.4,
# but this a2_mlp hash (ID 470-corrected model, fcf60738...) is not yet checked on a second numpy/scipy/miepython set (or Pyodide).
# Change these only when the table or the pipeline changes on purpose.
REFERENCE_TAU_SHA256 = "36e646fbc0bab6e4a4d7ad3e6e68670a7c45af7bf67df153a271ad0b0dc92aff"
REFERENCE_VALUES: list[tuple[tuple[int, int, int], float]] = [
    ((0, 0, 0), 0.4101176857948303),
    ((1, 7, 13), 2.0932393074035645),
    ((2, 16, 16), 4.0057549476623535),
    ((3, 31, 31), 6.851312637329102),
]
TOLERANCE = 1e-6  # on the sample values; shows the size of a drift when the hash differs


def synthetic_plvf() -> np.ndarray:
    """Deterministic smooth ramp, SYNTHETIC - not measurement data."""
    n = int(np.prod(SHAPE))
    return np.linspace(PLVF_LO, PLVF_HI, n, dtype=np.float32).reshape(SHAPE)


def tau_sha256(tau: np.ndarray) -> str:
    """SHA-256 of the exact float32 tau_true bytes (little-endian, C order)."""
    arr = np.ascontiguousarray(tau, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def check_reference(tau: np.ndarray) -> dict:
    """Compare tau_true with the reference: exact hash and sample values within TOLERANCE."""
    digest = tau_sha256(tau)
    samples = []
    for idx, ref in REFERENCE_VALUES:
        got = float(tau[idx])
        samples.append({"index": list(idx), "reference": ref, "value": got, "drift": got - ref})
    drift = max((abs(s["drift"]) for s in samples), default=0.0)
    drift = drift if np.isfinite(drift) else float("inf")
    hash_ok = digest == REFERENCE_TAU_SHA256
    values_ok = all(np.isfinite(s["value"]) for s in samples) and drift <= TOLERANCE
    return {
        "tau_true_sha256": digest,
        "reference_tau_sha256": REFERENCE_TAU_SHA256,
        "hash_ok": hash_ok,
        "values_ok": bool(values_ok),
        "max_abs_drift": drift,
        "reference_values": samples,
        "ok": bool(hash_ok and values_ok),
    }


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
    from sprayod.images import ImageOptions

    output = compute(params)
    # images too, so a frozen build proves its PNG/GIF writers work (does not change tau_true)
    rep = export(output, out_dir / "result", "npz", images=ImageOptions(png=True, gif=True, frame_rate_hz=67200.0))
    images = sorted(p.relative_to(out_dir).as_posix() for p in rep.images)
    result = {
        **check_reference(output.result.tau_true),
        "collection_half_angle_deg": round(float(output.camera.theta_c_deg), 6),
        "flag_fraction": float(output.result.flag_fraction),
        "files": sorted(p.relative_to(out_dir).as_posix() for p in rep.files),
        "images": images,
        "images_ok": len(images) == SHAPE[0] + 1 and all((out_dir / p).stat().st_size > 0 for p in images),
    }
    result["ok"] = bool(result["ok"] and result["images_ok"])
    (out_dir / "selftest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
