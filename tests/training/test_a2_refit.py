"""A2 Task 8a: offline ET refit tool (training.a2.refit) and the export_s1.fit_table refactor."""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.a2 import export_s1, merge, refit
from training.data import FEATURES, SEED, TARGET, load_dataset
from training.experiments.physics_residual import SPECS, design, fit_et_candidate, load_ratios, lookup_ratio
from training.lut import AXIS_KEYS, build_table

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "src" / "sprayod" / "models"
CSV_COLS = [*FEATURES, TARGET]
TREES = 6


@pytest.fixture(scope="module")
def small():
    df = load_dataset()
    keep = {c: sorted(df[c].unique())[:3] for c in CSV_COLS[:3]}
    sub = df[df[CSV_COLS[0]].isin(keep[CSV_COLS[0]]) & df[CSV_COLS[1]].isin(keep[CSV_COLS[1]])
             & df[CSV_COLS[2]].isin(keep[CSV_COLS[2]])].reset_index(drop=True)
    axes = {"half_angle_deg": np.array(keep[CSV_COLS[0]][:2], float), "n_eq": np.array(keep[CSV_COLS[1]][:2], float),
            "diameter_um": np.array(keep[CSV_COLS[2]][:2], float), "tau_meas": np.array([-0.2, 0.0, 0.2, 0.4])}
    return sub, load_ratios(), axes


def _hashes(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def test_fit_frame_has_csv_columns_only():
    f = refit.fit_frame(include_selection=False)
    assert list(f.columns) == CSV_COLS
    assert len(f) == len(load_dataset())
    m, src = refit.merged(include_selection=False)
    assert list(m.columns) == CSV_COLS and len(src) == len(m) and set(src) == {"csv"}


def test_fit_frame_selection_columns_and_no_v2c(monkeypatch, tmp_path):
    # tiny fake selection files; a V2c record must be refused, and the merged frame stays 5 columns
    rec = {"cond": "x", "range": 1, "half_angle_deg": 5.0, "f_stop": 2.0, "diameter_um": 3.4,
           "true_od": [0.5, 1.0], "measured_od_roi1mm": [0.4, 0.9], "measured_od": [0.4, 0.9]}
    ok = tmp_path / "runs.json"
    ok.write_text(json.dumps([rec]), encoding="utf-8")
    for name in ("RUNS_V2_ROI", "RUNS_V2B"):
        monkeypatch.setattr(merge, name, ok)
    f = refit.fit_frame(include_selection=True)
    assert list(f.columns) == CSV_COLS and len(f) == len(load_dataset()) + 4
    _, src = refit.merged(include_selection=True)
    assert (src == "V2").sum() == 2 and (src == "V2b").sum() == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{**rec, "set": "V2c"}]), encoding="utf-8")
    monkeypatch.setattr(merge, "RUNS_V2B", bad)
    with pytest.raises(ValueError):
        refit.fit_frame(include_selection=True)
    v2c_dir = ROOT / "training" / "results" / "v2c"
    monkeypatch.setattr(merge, "RUNS_V2B", v2c_dir / "runs.json")
    with pytest.raises(ValueError):
        refit.fit_frame(include_selection=True)


def test_cv_never_splits_a_condition(small):
    sub, _, _ = small
    folds = refit.cv_splits(sub, n_splits=5, seed=SEED)
    cond = sub[CSV_COLS[:3]].round(6).apply(tuple, axis=1).to_numpy()
    seen = {}
    for k, (tr, va) in enumerate(folds):
        assert not set(cond[tr]) & set(cond[va])
        for c in set(cond[va]):
            assert c not in seen  # one validation fold per condition
            seen[c] = k
    assert set(seen) == set(cond)


def test_cv_splits_equal_cv_folds_on_csv_and_accept_offgrid_angles(small):
    from training.data import cv_folds

    sub, _, _ = small
    for (a, b), (c, d) in zip(refit.cv_splits(sub), cv_folds(sub)):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    off = sub.copy()
    off[CSV_COLS[0]] = off[CSV_COLS[0]] + 0.37  # continuous angles must not break the stratifier
    assert len(refit.cv_splits(off)) == 5


def test_grouped_cv_et_numbers(small):
    sub, ratios, _ = small
    src = np.where(np.arange(len(sub)) % 2 == 0, "csv", "AL")  # fake source: half of the rows
    r = refit.grouped_cv_et(sub, source=src, n_splits=3, ratios=ratios, n_estimators=TREES)
    assert r["n_rows"] == len(sub) and r["n_conditions"] == sub[CSV_COLS[:3]].drop_duplicates().shape[0]
    assert r["overall"]["rmse"] > 0 and r["overall"]["n"] == len(sub)
    assert list(r["by_bin"]) == ["0-1", "1-2", "2-4", "4-6", "6-8.5"]
    assert sum(b["n"] for b in r["by_bin"].values()) == len(sub)
    c = r["csv_only"]
    assert c["n_rows"] == int((src == "csv").sum()) and c["overall"]["n"] == c["n_rows"]
    assert list(c["by_bin"]) == list(r["by_bin"])
    again = refit.grouped_cv_et(sub, source=src, n_splits=3, ratios=ratios, n_estimators=TREES)
    assert again["overall"]["rmse"] == r["overall"]["rmse"]  # deterministic


def test_export_writes_s1_table_and_leaves_shipped_models(small, tmp_path):
    sub, ratios, axes = small
    before = _hashes(SHIPPED)
    out = tmp_path / "batch9"
    card = refit.export(sub, out, axes=axes, n_estimators=TREES, ratios=ratios, batch=9, include_selection=True)
    assert _hashes(SHIPPED) == before
    z = np.load(out / "lut.npz")
    assert z["resid_od"].shape == tuple(len(axes[k]) for k in AXIS_KEYS) and np.all(np.isfinite(z["resid_od"]))
    on_disk = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
    assert on_disk == card
    assert card["table"] == "S1" and card["training_rows"] == len(sub)
    assert card["al_batches"] == 9 and card["include_selection"] is True
    assert card["engine"] == "a1_resid_nunes"


def test_export_default_dir_is_under_results():
    assert refit.batch_dir(0) == ROOT / "training" / "results" / "a2" / "al_models" / "batch0"


def test_export_s1_fit_table_matches_inline_original(small):
    sub, ratios, axes = small
    spec = SPECS["C_add"]
    model = fit_et_candidate(sub, ratios, spec, SEED, n_estimators=TREES)

    def resid(X):
        Z, _ = design(X, lookup_ratio(X, ratios), spec.extras)
        return model.tree.predict(Z)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in log", category=RuntimeWarning)
        ref = build_table(resid, axes, batch=export_s1.BUILD_BATCH).astype(np.float32)
    got = export_s1.fit_table(sub, ratios, axes, n_estimators=TREES)
    assert got.dtype == np.float32 and np.array_equal(got, ref)
