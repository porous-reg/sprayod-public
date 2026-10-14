"""Write a small SYNTHETIC I/I0 example for the sprayod raw input type.

SYNTHETIC - not measurement data. The frames come from a Gaussian optical
depth map and have no physical link to a real spray.

Usage:
    python examples/make_synthetic_raw.py [OUT_DIR]
Then run:
    sprayod correct --input-type raw --input OUT_DIR/synthetic_frames.npz --key frames \
        --i0 OUT_DIR/synthetic_i0.npz --i0-key i0 --half-angle 10 --diameter 7 \
        --focal 135 --fnumber 2.8 --distance 1230 --out OUT_DIR/run
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NOTE = "SYNTHETIC - not measurement data"


def main(out_dir: str = "examples/private/synthetic") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n, size = 5, 96
    y, x = np.mgrid[:size, :size].astype(np.float64)
    r2 = (x - size / 2) ** 2 + (y - size / 2) ** 2
    i0 = np.full((size, size), 1000.0)
    frames = np.stack([i0 * np.exp(-tau_peak * np.exp(-r2 / (2 * 12.0**2)))
                       for tau_peak in np.linspace(0.2, 2.0, n)]).astype(np.float32)
    np.savez(out / "synthetic_frames.npz", frames=frames, note=np.array(NOTE))
    np.savez(out / "synthetic_i0.npz", i0=i0.astype(np.float32), note=np.array(NOTE))
    print(f"{NOTE}: wrote {out / 'synthetic_frames.npz'} and {out / 'synthetic_i0.npz'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
