"""A2 selection harness: scores models on V2 + V2b only; V2c is refused."""
import json
from pathlib import Path

import numpy as np
import pytest

from training.a2 import select as sel

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "tests" / "data" / "v1_model"


def _need_runs():
    if not (sel.RUNS_V2.exists() and sel.RUNS_V2B.exists()):
        pytest.skip("V2/V2b runs files are git-ignored and missing")


def test_baseline_v1_fixture():
    _need_runs()
    s = sel.score_selection(V1)
    assert s["v2b"]["rmse"] == pytest.approx(0.3991, abs=5e-4)
    assert set(s) == {"v2", "v2b", "pooled"}
    assert s["pooled"]["rmse"] > 0 and "0-1" in s["pooled"]["by_bin"]


def test_shipped_finite_positive():
    _need_runs()
    r = sel.score_selection(None)["v2b"]["rmse"]
    assert np.isfinite(r) and r > 0


def test_refuses_v2c_path(tmp_path):
    d = tmp_path / "training" / "results" / "v2c"
    d.mkdir(parents=True)
    p = d / "v2c_runs.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        sel.score_selection(V1, runs_v2=p)
    _need_runs()  # the next call also loads the git-ignored default V2 runs file
    with pytest.raises(ValueError):
        sel.score_selection(V1, runs_v2b=ROOT / "training" / "results" / "v2c" / "v2c_runs.json")


def test_refuses_v2c_record(tmp_path):
    _need_runs()
    runs = json.loads(sel.RUNS_V2B.read_text(encoding="utf-8"))
    runs[0]["set"] = "V2c"
    p = tmp_path / "x.json"
    p.write_text(json.dumps(runs), encoding="utf-8")
    with pytest.raises(ValueError):
        sel.score_selection(V1, runs_v2b=p)


def test_refuses_v2d_path(tmp_path):
    d = tmp_path / "training" / "results" / "v2d"
    d.mkdir(parents=True)
    p = d / "v2d_runs.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="V2d"):
        sel.score_selection(V1, runs_v2=p)
    _need_runs()  # the next call also loads the git-ignored default V2 runs file
    with pytest.raises(ValueError, match="V2d"):
        sel.score_selection(V1, runs_v2b=ROOT / "training" / "results" / "v2d" / "v2d_runs.json")


def test_refuses_v2d_record(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps([{"set": "V2d", "cond": "D01"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="V2d"):
        sel._load(p)
    p.write_text(json.dumps([{"set": "AL", "cond": "A101"}]), encoding="utf-8")
    assert sel._load(p) == [{"set": "AL", "cond": "A101"}]


def test_compare_semantics():
    _need_runs()
    c = sel.compare(V1, None)
    assert c["diff"] == pytest.approx(c["b"] - c["a"])
    assert c["better"] == (c["diff"] < 0)
    assert c["better"]  # shipped model beats v1
