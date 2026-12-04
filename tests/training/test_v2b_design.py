import csv
import json

import numpy as np
import pytest

from training.v2 import design as v2
from training.v2b import design as v2b


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_seed_and_count():
    assert v2b.SEED == 20261106
    assert len(v2b.design()) == 24 == v2b.N


def test_reproducible_and_matches_csv():
    rows = v2b.design()
    assert rows == v2b.design()
    on_disk = _rows(v2b.OUT)
    assert len(on_disk) == 24
    assert [float(r["half_angle_deg"]) for r in on_disk] == [r["half_angle_deg"] for r in rows]
    assert list(on_disk[0]) == list(_rows(v2.OUT)[0])  # same columns as V2


def test_far_from_grid_by_v2_gaps():
    for r in v2b.design():
        assert v2._far(r["half_angle_deg"], v2.HA_GRID, v2.HA_GAP)
        assert v2._far(r["f_stop"], v2.F_GRID, v2.F_GAP)
        assert v2._far(r["diameter_um"], v2.D_GRID, v2.D_GAP_REL, rel=True)


def test_far_from_every_v2_condition_on_one_axis():
    old = [(float(r["half_angle_deg"]), float(r["f_stop"]), float(r["diameter_um"])) for r in _rows(v2.OUT)]
    assert len(old) == 24
    for r in v2b.design():
        for h, f, d in old:
            assert (abs(r["half_angle_deg"] - h) >= v2.HA_GAP or abs(r["f_stop"] - f) >= v2.F_GAP
                    or abs(r["diameter_um"] - d) / d >= v2.D_GAP_REL), (r, h, f, d)


def test_names_and_lens():
    for r in v2b.design():
        assert r["name_range1"].startswith("VAL2B_") and r["name_range1"].endswith("_Range1")
        assert r["name_range2"].startswith("VAL2B_") and r["name_range2"].endswith("_Range2")
        assert r["cond"].startswith("B")
        assert np.isclose(r["lens_diam_mm"], round(v2.F_SIM / r["f_stop"], 3))


def test_criteria_preregistered():
    if not (v2b.ROOT / "training/results/v2/v2_eval.json").exists():
        pytest.skip("git-ignored training/results/v2/v2_eval.json is missing")
    c = json.loads(v2b.CRITERIA.read_text(encoding="utf-8"))
    v2_thr = json.loads((v2b.ROOT / "training/results/v2/v2_eval.json").read_text(encoding="utf-8"))["threshold"]
    assert c["primary_rmse_max"] == 0.13185121558963528 == v2_thr
    assert c["tau_meas_bins"] == [0, 1, 2, 4, 6, 8]
    assert c["written_before_runs"] is True
    assert c["date"] == "2026-11-07"
    assert c["seed"] == 20261106
    assert "mass_closure" in c and "trusted_range_rule" in c
