"""The shipped real spray test set reproduces its expected summary."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sprayod.domain import FLAG_ABOVE_TRUSTED
from sprayod.pipeline import RunParams, compute

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "g2_plvf"


@pytest.fixture(scope="module")
def run():
    expected = json.loads((EXAMPLE / "expected_summary.json").read_text())
    s = expected["settings"]
    params = RunParams(
        input_type=s["input_type"], input=EXAMPLE / "iso_octane_G2_PLVF_4frames.npz", key=s["key"],
        plvf_unit=s["plvf_unit"], q_ext=s["q_ext"], half_angle=s["half_angle_deg"], diameter=s["diameter_um"],
        focal=s["focal_mm"], fnumber=s["f_number"], distance=s["working_distance_mm"],
    )
    return expected, compute(params)


def test_example_files_present():
    with np.load(EXAMPLE / "iso_octane_G2_PLVF_4frames.npz") as z:
        assert z["plvf"].shape == (4, 512, 512) and z["plvf"].dtype == np.float32
        assert list(z["source_cell_index_0based"]) == [36, 53, 86, 120]


def test_example_frame_means(run):
    expected, out = run
    tm, tt, fl = out.tau_meas, out.result.tau_true, out.result.flags
    assert out.camera.theta_c_deg == pytest.approx(expected["collection_half_angle_deg"], abs=1e-6)
    assert float(((fl.astype(np.int64) & ~FLAG_ABOVE_TRUSTED) != 0).mean()) == pytest.approx(
        expected["flag_fraction_all_pixels"], abs=1e-6)  # all pixels, validity bits 1, 2, 4 only
    for i, f in enumerate(expected["frames"]):
        m = tm[i] > 0.05
        assert int(m.sum()) == f["spray_pixels"]
        assert float(tm[i][m].mean()) == pytest.approx(f["mean_tau_measured"], abs=1e-3)
        assert float(tt[i][m].mean()) == pytest.approx(f["mean_tau_corrected"], abs=1e-3)
        bits = fl[i][m].astype(np.int64)
        assert float(((bits & ~FLAG_ABOVE_TRUSTED) != 0).mean()) == pytest.approx(
            f["flagged_spray_pixel_fraction"], abs=1e-3)  # validity bits 1, 2, 4
        assert float(((bits & FLAG_ABOVE_TRUSTED) != 0).mean()) == pytest.approx(
            f["above_trusted_spray_pixel_fraction"], abs=1e-3)  # bit 8


def test_example_hash(run):
    expected, out = run
    digest = hashlib.sha256(np.ascontiguousarray(out.result.tau_true).tobytes()).hexdigest()
    assert digest == expected["tau_true_sha256"]
