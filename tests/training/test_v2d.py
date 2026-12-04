import csv
import json

import numpy as np
import pytest

from training.v2 import design as v2
from training.v2b import design as v2b
from training.v2d import record as rec
from training.v2d import sample as v2d


needs_v2_runs = pytest.mark.skipif(not v2d.V2_RUNS.exists(),
                                   reason="git-ignored training/results/v2/v2_runs.json is missing")


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _far_from(r, old):
    return all(abs(r["half_angle_deg"] - h) >= v2.HA_GAP or abs(r["f_stop"] - f) >= v2.F_GAP
               or abs(r["diameter_um"] - d) / d >= v2.D_GAP_REL for h, f, d in old)


@needs_v2_runs
def test_design_distinct_from_all_sets():
    rows = v2d.design()
    assert len(rows) == 24 and rows[0]["cond"] == "D01" and rows[-1]["cond"] == "D24"
    assert all(r["name_range1"].startswith("VAL2D_HA") and r["name_range1"].endswith("_Range1")
               and r["name_range2"].endswith("_Range2") for r in rows)
    old = v2d.earlier_conditions()
    assert len(old) >= 24 * 3 + 72  # V2 csv+runs, V2b, V2c, AL 3 batches
    assert all(_far_from(r, old) for r in rows)
    for src in (v2.OUT, v2b.OUT, v2d.V2C_CSV, *v2d.AL_FILES):
        assert all(_far_from(r, [(float(x["half_angle_deg"]), float(x["f_stop"]), float(x["diameter_um"]))
                                 for x in _rows(src)]) for r in rows)


@needs_v2_runs
def test_inside_domain_and_grid():
    for r in v2d.design():
        assert 0 <= r["half_angle_deg"] <= 30 and 1 <= r["f_stop"] <= 8 and 2.5 <= r["diameter_um"] <= 21.5
        assert v2._far(r["half_angle_deg"], v2.HA_GRID, v2.HA_GAP)
        assert v2._far(r["f_stop"], v2.F_GRID, v2.F_GAP)
        assert v2._far(r["diameter_um"], v2.D_GRID, v2.D_GAP_REL, rel=True)
        assert np.isclose(r["lens_diam_mm"], round(135 / r["f_stop"], 3))
        assert r["name_range1"] == f"VAL2D_HA{r['half_angle_deg']:.1f}_f{r['f_stop']}_D{r['diameter_um']}um_Range1"


@needs_v2_runs
def test_design_deterministic_and_csv():
    assert v2d.design() == v2d.design()
    on_disk = _rows(v2d.OUT)
    assert [float(r["diameter_um"]) for r in on_disk] == [r["diameter_um"] for r in v2d.design()]
    assert list(on_disk[0]) == list(_rows(v2.OUT)[0])


def test_protocol_frozen():
    p = json.loads(v2d.PROTOCOL.read_text(encoding="utf-8"))
    assert p["set"] == "V2d" and p["seed"] == 20261120 == v2d.SEED
    assert p["bootstrap"]["n"] == 2000 and p["bootstrap"]["seed"] == 20261120
    refs = {m["id"]: m["ref"] for m in p["methods"]}
    assert refs["a"] == "shipped at evaluation time" and refs["b"] == "git ac565e1 src/sprayod/models"
    assert refs["c"] == "git 90662e0 src/sprayod/models" and refs["d"] == "tests/data/v1_model"
    assert refs["e"] == "tau_meas/R + a1.assemble_curve"
    assert p["methods"][0]["engine"] == "a2_mlp" and p["extraction_primary"] == "measured_od_roi1mm"


def test_record_requires_both_extractions(tmp_path):
    p = tmp_path / "r.json"
    with pytest.raises(SystemExit, match="roi1mm"):
        rec.record("D01", 1, {"measured_od": [0.1] * 8}, runs_path=p)
    with pytest.raises(SystemExit, match="8 values"):
        rec.record("D01", 1, {"measured_od_roi1mm": [0.1] * 8}, runs_path=p)
    assert not p.exists()
    assert rec.record("D01", 1, {"measured_od": [0.1] * 8, "measured_od_roi1mm": [0.2] * 8}, runs_path=p) == 1
    r = json.loads(p.read_text(encoding="utf-8"))[0]
    assert r["set"] == "V2d" and r["name"].startswith("VAL2D_")
    with pytest.raises(SystemExit, match="already recorded"):
        rec.record("D01", 1, {"measured_od": [0.1] * 8, "measured_od_roi1mm": [0.2] * 8}, runs_path=p)
    assert rec.RUNS.name == "v2d_runs.json" and rec.RUNS.parent.name == "v2d"
