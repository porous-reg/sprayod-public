import json

import numpy as np
import pytest

from sprayod.gui.selftest import run, synthetic_plvf


def test_selftest_deterministic(tmp_path):
    a = run(tmp_path / "a"); b = run(tmp_path / "b")
    assert a["tau_true_sha256"] == b["tau_true_sha256"] and a["n_eq"] == pytest.approx(2.8)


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

