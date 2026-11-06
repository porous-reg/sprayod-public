import csv
import json

import numpy as np
import pytest

from sprayod.domain import Condition
from sprayod.engine import Corrector
from training.v2b import evaluate as ev
from training.v2b import record as rec

CONDS = rec.CONDS


def _conds():
    return list(csv.DictReader(CONDS.open(encoding="utf-8")))


def _inverse_measured(corr, c, true_od):
    """Measured OD that the shipped model maps to ~true_od (inverse of the curve)."""
    cond = Condition(float(c["half_angle_deg"]), float(c["f_stop"]), float(c["diameter_um"]))
    res = corr.correct(np.linspace(0, 8, 801), cond)
    return [float(np.interp(t, np.asarray(res.tau_true, float), np.linspace(0, 8, 801))) for t in true_od]


def _fill(tmp_path, n_conds=24, roi=True, offset=0.0):
    corr = Corrector()
    p = tmp_path / "runs.json"
    for c in _conds()[:n_conds]:
        for rng in (1, 2):
            meas = _inverse_measured(corr, c, rec.TRUE_OD[rng])
            run = {"sim_id": 1, "measured_od": [m + offset for m in meas]}
            if roi:
                run["measured_od_roi1mm"] = [m + 0.01 for m in meas]
            rec.record(c["cond"], rng, run, runs_path=p)
    return p


def test_record_fields_and_dedup(tmp_path):
    p = tmp_path / "r.json"
    assert rec.record("B01", 1, {"measured_od": [0.1] * 8}, runs_path=p) == 1
    assert rec.record("B01", 2, {"measured_od": [0.1] * 8}, runs_path=p) == 2
    with pytest.raises(SystemExit, match="already recorded"):
        rec.record("B01", 1, {"measured_od": [0.2] * 8}, runs_path=p)
    r = json.loads(p.read_text(encoding="utf-8"))
    assert len(r) == 2 and r[0]["template_id"] == 710 and r[1]["template_id"] == 1824
    assert r[0]["true_od"] == rec.TRUE_OD[1] and r[0]["name"].startswith("VAL2B_")
    assert "measured_od_roi1mm" not in r[0]


def test_record_uses_v2_constants():
    from training.v2 import record as v2
    assert rec.TEMPLATE is v2.TEMPLATE and rec.TRUE_OD is v2.TRUE_OD and rec.EXTRACTION is v2.EXTRACTION


def test_record_validation(tmp_path):
    p = tmp_path / "r.json"
    with pytest.raises(SystemExit, match="unknown condition"):
        rec.record("A01", 1, {"measured_od": [0] * 8}, runs_path=p)
    with pytest.raises(SystemExit, match="8 values"):
        rec.record("B01", 1, {"measured_od": [0] * 7}, runs_path=p)
    with pytest.raises(SystemExit, match="roi1mm"):
        rec.record("B01", 1, {"measured_od": [0] * 8, "measured_od_roi1mm": [0] * 3}, runs_path=p)
    assert not p.exists()


def test_roi1mm_stored(tmp_path):
    p = tmp_path / "r.json"
    rec.record("B02", 2, {"measured_od": [1] * 8, "measured_od_roi1mm": [2] * 8}, runs_path=p)
    assert json.loads(p.read_text(encoding="utf-8"))[0]["measured_od_roi1mm"] == [2] * 8


def test_refuses_partial(tmp_path):
    p = _fill(tmp_path, n_conds=2, roi=False)
    with pytest.raises(SystemExit, match="refusing to score"):
        ev.evaluate(p)
    with pytest.raises(SystemExit, match="refusing to score"):
        ev.evaluate(tmp_path / "missing.json")


def test_partial_labelled_and_main_cli(tmp_path):
    p = _fill(tmp_path, n_conds=2, roi=False)
    out = ev.evaluate(p, partial=True)
    assert out["partial"] is True and out["runs"] == 4 and out["points"] == 32
    assert out["roi1mm"] is None
    dest = tmp_path / "o" / "eval.json"
    ev.main(["--partial", "--runs", str(p), "--out", str(dest)])
    assert json.loads(dest.read_text(encoding="utf-8"))["partial"] is True
    with pytest.raises(SystemExit):
        ev.main(["--runs", str(p), "--out", str(dest)])


@pytest.mark.slow
def test_full_run_perfect_inverse_passes_and_roi(tmp_path):
    p = _fill(tmp_path)
    out = ev.evaluate(p)
    assert out["partial"] is False and out["runs"] == 48 and out["points"] == 384
    assert out["a1"]["overall"]["rmse"] < 0.05 and out["pass"] is True
    assert out["trusted_tau_meas_max"] is not None
    assert out["a1"]["mass_closure"]["max_abs"] < 0.05
    assert set(out["a1"]["by_bin"]) == {"0-1", "1-2", "2-4", "4-6", "6-8"}
    assert sum(b["n"] for b in out["a1"]["by_bin"].values()) == 384
    assert all(np.isfinite(out[m]["overall"]["rmse"]) for m in ("a1", "v1", "no_correction"))
    assert out["a1"]["overall"]["n"] == out["v1"]["overall"]["n"] == 384
    assert "card_trusted_tau_meas_max" not in out or out["card_trusted_tau_meas_max"] <= 6
    assert out["roi1mm"]["a1"]["overall"]["n"] == 384
    assert out["no_correction"]["overall"]["rmse"] > out["a1"]["overall"]["rmse"]


@pytest.mark.slow
def test_full_run_bad_fails(tmp_path):
    p = _fill(tmp_path, roi=False, offset=0.5)
    out = ev.evaluate(p)
    assert out["pass"] is False and out["roi1mm"] is None


def test_trusted_range_rule():
    e = [0, 1, 2, 4, 6, 8]
    m = 0.132
    assert ev.trusted_range([0.05, 0.1, 0.1, 0.1, 0.1], e, m) == 8
    assert ev.trusted_range([0.05, 0.1, 0.2, 0.1, 0.1], e, m) == 2  # contiguous: later passes ignored
    assert ev.trusted_range([0.05, 0.1, 0.132, 0.5, 0.1], e, m) == 4  # <= inclusive
    assert ev.trusted_range([0.3, 0.1, 0.1, 0.1, 0.1], e, m) is None
    assert ev.trusted_range([0.05, 0.1, None, 0.1, 0.1], e, m) == 2  # empty bin ends the run


def test_bin_index_edges():
    e = [0, 1, 2, 4, 6, 8]
    idx = ev.bin_index(np.array([-0.1, 0, 0.99, 1, 3.99, 4, 7.99, 8, 9]), e)
    assert idx.tolist() == [0, 0, 0, 1, 2, 3, 4, 4, 4]


def test_card_trusted_rule():
    e = [0, 1, 2, 4, 6, 8]
    assert ev.card_trusted(None, e) == 0.0
    assert ev.card_trusted(8, e) is None
    assert ev.card_trusted(4, e) == 4.0


def _run(cond, rng, meas=None):
    return {"cond": cond, "range": rng, "measured_od": meas or [0.1] * 8, "true_od": [0.5] * 8}


def test_validate_runs_nonfinite_and_duplicates():
    with pytest.raises(SystemExit, match="non-finite"):
        ev.validate_runs([_run("B01", 1, [0.1] * 7 + [float("nan")])])
    with pytest.raises(SystemExit, match="non-finite"):
        ev.validate_runs([_run("B01", 1, [0.1] * 7 + [float("inf")])])
    with pytest.raises(SystemExit, match="duplicate"):
        ev.validate_runs([_run("B01", 1), _run("B01", 1)])
    ev.validate_runs([_run("B01", 1), _run("B01", 2)])  # partial: fine


def test_validate_runs_full_structure():
    good = [_run(f"B{i:02d}", k) for i in range(1, 25) for k in (1, 2)]
    ev.validate_runs(good)
    bad = [_run(f"B{i:02d}", 1) for i in range(1, 25)] + [_run(f"B{i:02d}", 2) for i in range(1, 24)] + [_run("B99", 1)]
    assert len(bad) == 48
    with pytest.raises(SystemExit, match="24 unique conditions"):
        ev.validate_runs(bad)


def test_evaluate_rejects_nonfinite(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([_run("B01", 1, [0.1] * 7 + [float("nan")])]), encoding="utf-8")
    with pytest.raises(SystemExit, match="non-finite"):
        ev.evaluate(p, partial=True)
