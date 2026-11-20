"""A2 active-learning tools: acquire (propose / check_set_std), al_record, merge."""
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from training.a2 import acquire, al_record, merge  # noqa: E402
from training.data import SEED, load_dataset  # noqa: E402
from training.experiments.physics_residual import load_ratios  # noqa: E402
from training.v2 import design as v2d  # noqa: E402
from training.v2b import design as v2bd  # noqa: E402
from training.v2c import design as v2cd  # noqa: E402


def _fake_ratio(ha, f, d):
    return float(0.6 + 0.3 * np.exp(-float(d) / 10.0))


@pytest.fixture(autouse=True)
def fast_ratio(monkeypatch, tmp_path):
    monkeypatch.setattr(acquire, "condition_ratio", _fake_ratio)
    monkeypatch.setattr(acquire, "R_CACHE", tmp_path / "r_cache.json")


@pytest.fixture(scope="module")
def gp():
    from training.a2.gp import ResidualGP

    df, ratios = load_dataset(), load_ratios()
    sub = df.sample(1500, random_state=SEED)
    return ResidualGP(n_hyp=600, hyp_iters=30, device="cpu").fit(sub, ratios)


def _all_existing_conditions():
    return v2cd._read(v2d.OUT) + v2cd._read(v2bd.OUT) + v2cd._read(v2cd.OUT) + v2cd._read(acquire.V2D_CSV)


def _clash(h, f, d, old):
    """True if (h, f, d) is within all three V2b gaps of some condition in old."""
    return not v2bd._distinct_from_v2(h, f, d, old)


def test_propose_distinct(gp, tmp_path):
    rows = acquire.propose(gp, n=24, batch=1, seed=7, out=tmp_path / "al_batch1.csv", al_dir=tmp_path)
    assert len(rows) == 24
    assert [r["cond"] for r in rows] == [f"A1{k:02d}" for k in range(1, 25)]
    old = _all_existing_conditions()
    for r in rows:
        h, f, d = r["half_angle_deg"], r["f_stop"], r["diameter_um"]
        assert not _clash(h, f, d, old)
        assert v2d._far(h, v2d.HA_GRID, v2d.HA_GAP) and v2d._far(f, v2d.F_GRID, v2d.F_GAP)
        assert v2d._far(d, v2d.D_GRID, v2d.D_GAP_REL, rel=True)
        assert r["name_range1"] == f"AL1_HA{h}_f{f}_D{d}um_Range1"
        assert r["name_range2"].endswith("_Range2")
    own = [(r["half_angle_deg"], r["f_stop"], r["diameter_um"]) for r in rows]
    for i, c in enumerate(own):
        assert not _clash(*c, own[:i] + own[i + 1:])
    # CSV has the V2c layout
    with (tmp_path / "al_batch1.csv").open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        got = list(rd)
        assert rd.fieldnames == csv.DictReader(v2cd.OUT.open(encoding="utf-8")).fieldnames
        assert len(got) == 24
    # a second batch avoids the first one
    rows2 = acquire.propose(gp, n=24, batch=2, seed=8, out=tmp_path / "al_batch2.csv", al_dir=tmp_path)
    assert rows2[0]["cond"] == "A201"
    for r in rows2:
        assert not _clash(r["half_angle_deg"], r["f_stop"], r["diameter_um"], own)


def test_propose_prefers_small_d(gp, tmp_path):
    rows = acquire.propose(gp, n=24, batch=1, seed=7, out=tmp_path / "b.csv", al_dir=tmp_path)
    pool = acquire.candidate_pool(seed=7)
    assert np.median([r["diameter_um"] for r in rows]) < np.median(pool[:, 2])


def test_check_set_std(gp):
    a = acquire.check_set_std(gp)
    assert np.isfinite(a) and a > 0
    assert a == acquire.check_set_std(gp)
    assert acquire.check_set_std(gp, stat="max") == a
    assert acquire.check_set_std(gp, stat="mean") < a


class _Stub:
    """GP stand-in: std = tau_meas / 8, so max = 1.0 and mean < 1."""

    def __init__(self):
        self.ratio_map = {}

    def predict_std(self, X, R=None, noise=False):
        return np.asarray(X)[:, 3] / 8.0


def test_check_set_shape():
    X = acquire.check_set()
    assert X.shape == (500, 4) and len(np.unique(X[:, :3], axis=0)) == 100
    assert sorted(set(X[:, 3])) == [1.0, 2.75, 4.5, 6.25, 8.0]


def test_check_set_std_max_vs_mean():
    g = _Stub()
    assert acquire.check_set_std(g) == pytest.approx(1.0)  # default stat is max
    assert acquire.check_set_std(g, stat="max") == pytest.approx(1.0)
    assert acquire.check_set_std(g, stat="mean") == pytest.approx(np.mean([1, 2.75, 4.5, 6.25, 8]) / 8)
    with pytest.raises(ValueError):
        acquire.check_set_std(g, stat="median")


def test_r_cache_on_disk(monkeypatch):
    calls = []

    def counting(ha, f, d):
        calls.append((ha, f, d))
        return _fake_ratio(ha, f, d)

    monkeypatch.setattr(acquire, "condition_ratio", counting)
    acquire.check_set_std(_Stub())
    assert len(calls) == 100 and acquire.R_CACHE.exists()
    calls.clear()
    acquire.check_set_std(_Stub())  # new GP object (empty ratio_map): all from the disk cache
    assert calls == []
    assert not list(acquire.R_CACHE.parent.glob("*.tmp"))


def test_stop_rule(tmp_path):
    base = tmp_path / "al_stop.json"
    g = _Stub()
    r1 = acquire.stop_rule(g, base)
    assert r1["value"] == r1["baseline"] and r1["stop"] is False and base.exists()

    class Half(_Stub):
        def predict_std(self, X, R=None, noise=False):
            return super().predict_std(X) * 0.4

    r2 = acquire.stop_rule(Half(), base)
    assert r2["baseline"] == r1["baseline"] and r2["value"] == pytest.approx(0.4) and r2["stop"] is True
    assert acquire.stop_rule(g, base)["stop"] is False


# ---------------------------------------------------------------- record
def _conds_csv(path: Path):
    path.write_text("cond,half_angle_deg,f_stop,diameter_um,lens_diam_mm,name_range1,name_range2\n"
                    "A101,12.3,2.34,5.5,57.692,AL1_x_Range1,AL1_x_Range2\n", encoding="utf-8")


def _run(roi=True):
    r = {"sim_id": 1, "measured_od": [0.1 * k for k in range(1, 9)], "I0": 100.0}
    if roi:
        r["measured_od_roi1mm"] = [0.11 * k for k in range(1, 9)]
    return r


def test_record_requires_roi1mm(tmp_path):
    c, out = tmp_path / "al_batch1.csv", tmp_path / "al_runs.json"
    _conds_csv(c)
    with pytest.raises(SystemExit):
        al_record.record("A101", 1, _run(roi=False), batch=1, runs_path=out, conds_path=c)
    assert not out.exists()
    n = al_record.record("A101", 1, _run(), batch=1, runs_path=out, conds_path=c)
    assert n == 1
    rec = json.loads(out.read_text(encoding="utf-8"))[0]
    assert rec["set"] == "AL" and rec["batch"] == 1 and rec["cond"] == "A101"
    with pytest.raises(SystemExit):  # duplicate
        al_record.record("A101", 1, _run(), batch=1, runs_path=out, conds_path=c)


# ---------------------------------------------------------------- merge
def _runs(cond, ha, f, d, rng, vals, set_=None, **extra):
    r = {"cond": cond, "half_angle_deg": ha, "f_stop": f, "diameter_um": d, "range": rng,
         "true_od": [0.5 * k for k in range(1, 9)] if rng == 1 else [4.5 + 0.5 * k for k in range(8)]}
    r.update(vals)
    if set_:
        r["set"] = set_
    r.update(extra)
    return r


@pytest.fixture
def fixtures(tmp_path, monkeypatch):
    m = [0.1 * k for k in range(1, 9)]
    r = [0.2 * k for k in range(1, 9)]
    al = tmp_path / "al_runs.json"
    al.write_text(json.dumps([_runs("A101", 12.3, 2.34, 5.5, 1, {"measured_od": m, "measured_od_roi1mm": r},
                                    "AL", batch=1)]), encoding="utf-8")
    v2 = tmp_path / "v2_runs.json"
    v2.write_text(json.dumps([_runs("V01", 7.7, 3.3, 4.0, 1, {"measured_od": m})]), encoding="utf-8")
    v2r = tmp_path / "v2_runs_roi1mm.json"  # absent until a test writes it
    v2b = tmp_path / "v2b_runs.json"
    v2b.write_text(json.dumps([_runs("B01", 6.0, 7.31, 4.4, 1, {"measured_od": m, "measured_od_roi1mm": r})]),
                   encoding="utf-8")
    monkeypatch.setattr(merge, "RUNS_AL", al)
    monkeypatch.setattr(merge, "RUNS_V2", v2)
    monkeypatch.setattr(merge, "RUNS_V2_ROI", v2r)
    monkeypatch.setattr(merge, "RUNS_V2B", v2b)
    return {"al": al, "v2": v2, "v2r": v2r, "v2b": v2b, "m": m, "r": r}


def test_merge_extraction(fixtures):
    base = load_dataset()
    f = merge.training_frame(include_selection=False)
    assert list(f.columns[:5]) == list(base.columns) and len(f) == len(base) + 8
    pd.testing.assert_frame_equal(f.iloc[:len(base)][list(base.columns)].reset_index(drop=True), base,
                                  check_dtype=False)  # concat widens int half-angle to float; values equal
    al = f[f["source"] == "AL"]
    assert (al["extraction"] == "roi1mm").all()
    np.testing.assert_allclose(al["measured_od"], fixtures["r"])  # roi1mm, not the 60 % values
    assert set(f["source"]) == {"csv", "AL"}


def test_merge_v2_fallback_warns(fixtures):
    with pytest.warns(UserWarning, match="60"):
        f = merge.training_frame(include_selection=True)
    v2 = f[f["source"] == "V2"]
    assert (v2["extraction"] == "60pct").all() and len(v2) == 8
    np.testing.assert_allclose(v2["measured_od"], fixtures["m"])
    v2b = f[f["source"] == "V2b"]
    assert (v2b["extraction"] == "roi1mm").all()
    np.testing.assert_allclose(v2b["measured_od"], fixtures["r"])


def test_merge_v2_roi1mm_when_present(fixtures):
    recs = json.loads(fixtures["v2"].read_text(encoding="utf-8"))
    recs[0]["measured_od_roi1mm"] = fixtures["r"]
    fixtures["v2r"].write_text(json.dumps(recs), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = merge.training_frame(include_selection=True)
    v2 = f[f["source"] == "V2"]
    assert (v2["extraction"] == "roi1mm").all()
    np.testing.assert_allclose(v2["measured_od"], fixtures["r"])


def test_merge_refuses_v2c(fixtures, tmp_path, monkeypatch):
    recs = json.loads(fixtures["al"].read_text(encoding="utf-8"))
    recs[0]["set"] = "V2c"
    fixtures["al"].write_text(json.dumps(recs), encoding="utf-8")
    with pytest.raises(ValueError, match="V2c"):
        merge.training_frame(include_selection=False)
    d = tmp_path / "results" / "v2c"
    d.mkdir(parents=True)
    p = d / "v2c_runs.json"
    p.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(merge, "RUNS_AL", p)
    with pytest.raises(ValueError, match="V2c"):
        merge.training_frame(include_selection=False)


def test_merge_refuses_v2d(fixtures, tmp_path, monkeypatch):
    recs = json.loads(fixtures["al"].read_text(encoding="utf-8"))
    recs[0]["set"] = "V2d"
    fixtures["al"].write_text(json.dumps(recs), encoding="utf-8")
    with pytest.raises(ValueError, match="V2d"):
        merge.training_frame(include_selection=False)
    d = tmp_path / "results" / "v2d"
    d.mkdir(parents=True)
    p = d / "v2d_runs.json"
    p.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(merge, "RUNS_AL", p)
    with pytest.raises(ValueError, match="V2d"):
        merge.training_frame(include_selection=False)


def test_existing_includes_v2d_conditions(tmp_path):
    """V2d conditions count as existing conditions for AL (read from the committed CSV, not from results)."""
    old = acquire._existing(tmp_path, batch=1)
    v2d_conds = v2cd._read(acquire.V2D_CSV)
    assert len(v2d_conds) == 24 and set(v2d_conds) <= set(old)


def test_merge_missing_al_is_csv_only(fixtures):
    fixtures["al"].unlink()
    f = merge.training_frame(include_selection=False)
    assert set(f["source"]) == {"csv"}
