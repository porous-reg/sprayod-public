import csv
import json

import numpy as np
import pytest

from training.v2 import design as v2
from training.v2b import design as v2b
from training.v2c import design as v2c
from training.v2c import evaluate as ev
from training.v2c import record as rec


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _far_from(r, old):
    return all(abs(r["half_angle_deg"] - h) >= v2.HA_GAP or abs(r["f_stop"] - f) >= v2.F_GAP
               or abs(r["diameter_um"] - d) / d >= v2.D_GAP_REL for h, f, d in old)


def test_design_distinct():
    rows = v2c.design()
    assert len(rows) == 24 and rows[0]["cond"] == "C01" and rows[-1]["cond"] == "C24"
    for name in ("VAL2C_", ):
        assert all(r["name_range1"].startswith(name) and r["name_range2"].endswith("_Range2") for r in rows)
    for src in (v2.OUT, v2b.OUT):
        old = [(float(r["half_angle_deg"]), float(r["f_stop"]), float(r["diameter_um"])) for r in _rows(src)]
        assert len(old) == 24
        assert all(_far_from(r, old) for r in rows)
    for r in rows:
        assert v2._far(r["half_angle_deg"], v2.HA_GRID, v2.HA_GAP)
        assert v2._far(r["f_stop"], v2.F_GRID, v2.F_GAP)
        assert v2._far(r["diameter_um"], v2.D_GRID, v2.D_GAP_REL, rel=True)
        assert np.isclose(r["lens_diam_mm"], round(v2.F_SIM / r["f_stop"], 3))


def test_design_deterministic_and_csv():
    assert v2c.design() == v2c.design()
    on_disk = _rows(v2c.OUT)
    assert [float(r["diameter_um"]) for r in on_disk] == [r["diameter_um"] for r in v2c.design()]
    assert list(on_disk[0]) == list(_rows(v2.OUT)[0])


def test_criteria_frozen():
    c = json.loads(v2c.CRITERIA.read_text(encoding="utf-8"))
    assert c["set"] == "V2c" and c["seed"] == 20261117 == v2c.SEED
    assert c["primary_rmse_max"] == 0.13185121558963528
    assert c["extraction_primary"] == "measured_od_roi1mm"
    assert c["g3_sealed"] is True
    assert c["tau_meas_bins"] == [0, 1, 2, 4, 6, 8]
    g3 = "\n".join(c["g3_frozen_criterion"]) if isinstance(c["g3_frozen_criterion"], list) else c["g3_frozen_criterion"]
    assert "1.05" in g3 and "ecn_roi" in g3


def test_record_requires_roi1mm(tmp_path):
    p = tmp_path / "r.json"
    with pytest.raises(SystemExit, match="roi1mm"):
        rec.record("C01", 1, {"measured_od": [0.1] * 8}, runs_path=p)
    with pytest.raises(SystemExit, match="8 values"):
        rec.record("C01", 1, {"measured_od": [0.1] * 8, "measured_od_roi1mm": [0.1] * 3}, runs_path=p)
    with pytest.raises(SystemExit, match="8 values"):
        rec.record("C01", 1, {"measured_od_roi1mm": [0.1] * 8}, runs_path=p)
    assert not p.exists()
    assert rec.record("C01", 1, {"measured_od": [0.1] * 8, "measured_od_roi1mm": [0.2] * 8}, runs_path=p) == 1
    r = json.loads(p.read_text(encoding="utf-8"))[0]
    assert r["set"] == "V2c" and r["name"].startswith("VAL2C_") and r["measured_od_roi1mm"] == [0.2] * 8
    with pytest.raises(SystemExit, match="already recorded"):
        rec.record("C01", 1, {"measured_od": [0.1] * 8, "measured_od_roi1mm": [0.2] * 8}, runs_path=p)


def _fixture(tmp_path):
    p = tmp_path / "r.json"
    for rng in (1, 2):
        rec.record("C01", rng, {"measured_od": [0.1, 0.5, 1, 1.5, 2, 3, 4, 5],
                                "measured_od_roi1mm": [0.12, 0.52, 1.02, 1.5, 2.1, 3, 4.1, 5]}, runs_path=p)
    return p


def test_evaluate_uses_model_dir(tmp_path):
    p = _fixture(tmp_path)
    out = ev.evaluate(None, p)
    assert np.isfinite(out["overall"]["rmse"]) and out["overall"]["n"] == 16
    assert set(out) >= {"overall", "by_bin", "trusted_tau_meas_max", "pass"}
    assert out["partial"] is True and out["key"] == "measured_od_roi1mm"
    from sprayod.engine import Corrector
    shipped = Corrector().model_dir if hasattr(Corrector(), "model_dir") else None
    out2 = ev.evaluate(shipped, p, key="measured_od")
    assert np.isfinite(out2["overall"]["rmse"]) and out2["key"] == "measured_od"
    assert out["overall"]["rmse"] != out2["overall"]["rmse"]
