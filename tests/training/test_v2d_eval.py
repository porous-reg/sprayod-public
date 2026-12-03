"""V2d evaluation script tests; synthetic runs only (V2b runs relabelled), never real V2d data."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from training.v2d import evaluate as ev

ROOT = Path(__file__).resolve().parents[2]
V2B = ROOT / "training" / "results" / "v2b" / "v2b_runs.json"
needs_v2b = pytest.mark.skipif(not V2B.exists(), reason="V2b runs not on disk")


def _synthetic(tmp_path, n=2, label="V2d"):
    runs = json.loads(V2B.read_text(encoding="utf-8"))[:n]
    for r in runs:
        r["set"] = label
        r["name"] = r["name"].replace("VAL2B_", "VAL2D_")
        r.setdefault("measured_od_roi1mm", r["measured_od"])
    p = tmp_path / "runs.json"
    p.write_text(json.dumps(runs), encoding="utf-8")
    return p


@needs_v2b
def test_refuses_partial_without_flag(tmp_path):
    with pytest.raises(SystemExit, match="refusing"):
        ev.evaluate(_synthetic(tmp_path), partial=False)


@needs_v2b
def test_refuses_non_v2d_and_missing(tmp_path):
    with pytest.raises(SystemExit, match="non-V2d"):
        ev.evaluate(_synthetic(tmp_path, label="V2b"), partial=True)
    with pytest.raises(SystemExit, match="no runs"):
        ev.evaluate(tmp_path / "absent.json", partial=True)


@needs_v2b
def test_partial_scores_all_methods(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "S1_CACHE", tmp_path / "s1")
    methods = ev.build_methods(s1_cache=tmp_path / "s1")
    out = ev.evaluate(_synthetic(tmp_path), partial=True, methods=methods, boot_n=50)
    assert out["partial"] and out["runs"] == 2 and out["set"] == "V2d"
    p = out["primary"]
    assert set(p["methods"]) >= set("abcde") and p["sota"]["verdict"] in ("SOTA", "not SOTA")
    assert out["model_sha256"]["c"] == ev.S1_LUT_SHA and out["model_sha256"]["b"] == ev.POST_AL_LUT_SHA
    m = p["methods"]["a"]
    assert set(m["by_true_bin"]) == {"0-1", "1-2", "2-4", "4-6", "6-8"} and "relative_rmse_true_ge_1" in m
    assert m["per_condition"] and out["secondary_60pct"]["key"] == "measured_od"


def _rm(e):
    return float(np.sqrt(np.mean(e**2)))


def test_bootstrap_verdict_toy():
    rng = np.random.default_rng(1)
    cond = np.repeat([f"C{i:02d}" for i in range(24)], 16)
    good, bad = rng.normal(0, 0.05, cond.size), rng.normal(0, 0.20, cond.size)
    win = ev.sota_verdict({"a": _rm(good), "b": _rm(bad), "c": _rm(bad) * 1.1},
                          {"a": good, "b": bad, "c": bad * 1.1}, cond)
    assert win["verdict"] == "SOTA" and win["best_other"] == "b" and win["bootstrap"]["ci95"][1] < 0
    lose = ev.sota_verdict({"a": _rm(bad), "b": _rm(good)}, {"a": bad, "b": good}, cond)
    assert lose["verdict"] == "not SOTA" and not lose["a_lowest_rmse"]
    # lowest RMSE but a negligible gap: the CI contains 0, so not SOTA
    tie = ev.sota_verdict({"a": _rm(good), "b": _rm(good * 1.001)}, {"a": good, "b": good * 1.001}, cond)
    assert tie["a_lowest_rmse"] and tie["bootstrap"]["ci95"][1] < 0  # paired: even a constant 0.1 % gap is consistent
    noisy = rng.normal(0, 0.05, cond.size)
    close = ev.sota_verdict({"a": _rm(good), "b": _rm(noisy)}, {"a": good, "b": noisy}, cond)
    assert close["verdict"] == "not SOTA" and close["bootstrap"]["ci95"][1] >= 0


def test_bootstrap_deterministic():
    e = np.random.default_rng(2).normal(0, 0.1, 96)
    c = np.repeat(list("abcdef"), 16)
    assert ev.bootstrap_diff(e, e * 1.2, c, 100) == ev.bootstrap_diff(e, e * 1.2, c, 100)


def _has_commit(c: str) -> bool:
    r = subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=ROOT, capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _has_commit("90662e0"), reason="git history with commit 90662e0 is not available")
def test_materialise_s1_sha(tmp_path):
    d = ev.materialise_s1(tmp_path / "s1")
    assert ev._sha(d / "lut.npz") == ev.S1_LUT_SHA and (d / "model_card.json").is_file()
    with pytest.raises(SystemExit, match="sha256"):
        ev.materialise_s1(tmp_path / "bad", want_sha="0" * 64)


@needs_v2b
def test_refuses_non_val2d_names(tmp_path):
    p = _synthetic(tmp_path)
    runs = json.loads(p.read_text(encoding="utf-8"))
    runs[0]["name"] = "VAL2B_x"
    p.write_text(json.dumps(runs), encoding="utf-8")
    with pytest.raises(SystemExit, match="VAL2D_"):
        ev.evaluate(p, partial=True)


def _main(tmp_path, monkeypatch, out, *args):
    monkeypatch.setattr(ev, "evaluate", lambda runs, partial: {"partial": partial})
    monkeypatch.setattr(ev, "_print", lambda o: None)
    ev.main(["--runs", str(tmp_path / "r.json"), *(["--out", str(out)] if out else []), *args])


def test_full_result_not_overwritten(tmp_path, monkeypatch, capsys):
    out = tmp_path / "full.json"
    out.write_text(json.dumps({"partial": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match="force-rerun"):
        _main(tmp_path, monkeypatch, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {"partial": False}
    _main(tmp_path, monkeypatch, out, "--force-rerun")
    assert "WARNING" in capsys.readouterr().out


def test_partial_default_path(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "OUT_PARTIAL", tmp_path / "p.json")
    monkeypatch.setattr(ev, "OUT", tmp_path / "full.json")
    _main(tmp_path, monkeypatch, None, "--partial")
    assert (tmp_path / "p.json").exists() and not (tmp_path / "full.json").exists()
