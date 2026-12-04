import json

import numpy as np
import pytest

from sprayod.camera import angle_from_ref_fstop
from sprayod.gui.selftest import (
    REFERENCE_TAU_SHA256, REFERENCE_VALUES, TOLERANCE, run, synthetic_plvf,
)


def test_selftest_deterministic(tmp_path):
    a = run(tmp_path / "a"); b = run(tmp_path / "b")
    assert a["tau_true_sha256"] == b["tau_true_sha256"]
    assert a["collection_half_angle_deg"] == pytest.approx(angle_from_ref_fstop(2.8), abs=1e-6)
    assert "n_eq" not in a


def test_selftest_writes_json_and_outputs(tmp_path):
    res = run(tmp_path)
    saved = json.loads((tmp_path / "selftest.json").read_text(encoding="utf-8"))
    assert saved["tau_true_sha256"] == res["tau_true_sha256"]
    assert len(res["tau_true_sha256"]) == 64
    names = {p.split("/")[-1].split("\\")[-1] for p in res["files"]}
    assert "metadata.json" in names and any(n.startswith("tau_true") for n in names)


def test_synthetic_plvf_gives_tau_in_supported_range():
    plvf = synthetic_plvf()
    assert plvf.shape == (4, 32, 32) and plvf.dtype == np.float32
    tau = plvf * 3 * 1.985 / (2 * 7e-3)  # mm, d = 7 um
    assert 0.15 < tau.min() and tau.max() < 3.1


def test_main_self_test_flag_runs_headless(tmp_path):
    from sprayod.gui.app import main

    out = tmp_path / "st"
    assert main(["sprayod-gui", "--self-test", str(out)]) == 0
    assert (out / "selftest.json").is_file()


def test_main_self_test_without_dir_fails(tmp_path):
    from sprayod.gui.app import main

    assert main(["sprayod-gui", "--self-test"]) == 2



def test_selftest_matches_reference(tmp_path):
    res = run(tmp_path)
    assert res["tau_true_sha256"] == REFERENCE_TAU_SHA256
    assert res["hash_ok"] is True and res["values_ok"] is True and res["ok"] is True
    assert res["max_abs_drift"] <= TOLERANCE
    assert len(res["reference_values"]) == len(REFERENCE_VALUES) >= 4
    assert res["collection_half_angle_deg"] == round(res["collection_half_angle_deg"], 6)


def test_check_reports_drift_size():
    from sprayod.gui.selftest import check_reference

    tau = np.zeros((4, 32, 32), dtype=np.float32)
    for idx, ref in REFERENCE_VALUES:
        tau[idx] = ref
    ok = check_reference(tau)
    assert ok["values_ok"] and not ok["hash_ok"]  # other pixels differ
    k, ref = REFERENCE_VALUES[0]
    tau[k] = ref + 1e-3
    bad = check_reference(tau)
    assert not bad["values_ok"] and bad["max_abs_drift"] == pytest.approx(1e-3, rel=1e-3)
    assert not bad["ok"]


def test_main_self_test_returns_3_on_reference_mismatch(tmp_path, monkeypatch):
    import json as _json

    from sprayod.gui import selftest
    from sprayod.gui.app import main

    monkeypatch.setattr(selftest, "REFERENCE_TAU_SHA256", "0" * 64)
    assert main(["sprayod-gui", "--self-test", str(tmp_path)]) == 3
    saved = _json.loads((tmp_path / "selftest.json").read_text(encoding="utf-8"))
    assert saved["ok"] is False and saved["hash_ok"] is False and saved["values_ok"] is True


def test_selftest_writes_images(tmp_path):
    from sprayod.gui.selftest import run

    res = run(tmp_path)
    assert res["images"] == ["result/images/animation.gif"] + [f"result/images/frame_000{i}.png" for i in range(1, 5)]
    assert res["images_ok"] is True
