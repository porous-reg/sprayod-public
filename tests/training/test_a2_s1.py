"""S1: the A1 residual table on denser axes (training.a2.export_s1, training.lut.TABLE_AXES_S1)."""
import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.lut import TABLE_AXES, TABLE_AXES_S1

ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT / "training" / "results" / "a2" / "s1_models"
MAX_BYTES = 25 * 2**20


def _s1_dir() -> Path:
    """The shipped model if it is S1, else the git-ignored staging folder; skip if neither."""
    shipped = Path(str(resources.files("sprayod.models")))
    card = json.loads((shipped / "model_card.json").read_text(encoding="utf-8"))
    if card.get("table") == "S1":
        return shipped
    if (STAGING / "lut.npz").exists():
        return STAGING
    pytest.skip("no S1 model written (run python -m training.a2.export_s1)")


def test_s1_axes():
    d, d0 = TABLE_AXES_S1["diameter_um"], TABLE_AXES["diameter_um"]
    assert len(d) >= 2 * len(d0) and np.all(np.diff(d) > 0)
    assert np.all(np.isin(np.round(d0, 6), np.round(d, 6)))  # the old nodes stay (training diameters too)
    assert np.all(np.isin(np.arange(0, 31, 5), np.round(a := TABLE_AXES_S1["half_angle_deg"], 6)))
    assert d[0] == pytest.approx(2.5) and d[-1] == pytest.approx(21.5)
    step = np.diff(np.log(d))
    small = d[1:] <= 8.549 + 1e-9
    assert step[small].max() < step[~small].min()  # densest below 8.549 um
    a = TABLE_AXES_S1["half_angle_deg"]
    assert a[0] == 0 and a[-1] == pytest.approx(30) and np.diff(a).max() <= 2.5 + 1e-9
    n = TABLE_AXES_S1["n_eq"]
    assert n[0] == pytest.approx(1) and n[-1] == pytest.approx(8) and np.diff(n).max() <= 0.5 + 1e-9
    assert np.all(np.isin(np.arange(1.0, 8.01, 0.5), np.round(n, 6)))  # the training N_eq levels are nodes
    t = TABLE_AXES_S1["tau_meas"]
    assert t[0] == pytest.approx(-0.2) and t[-1] == pytest.approx(8.0) and np.all(np.diff(t) > 0)
    assert np.count_nonzero(t == 0.0) == 1  # assemble_curve needs exactly one 0 node
    assert TABLE_AXES["diameter_um"].size == 15 and TABLE_AXES["tau_meas"].size == 821  # A1 axes unchanged


def test_s1_size():
    d = _s1_dir()
    assert (d / "lut.npz").stat().st_size <= MAX_BYTES
    card = json.loads((d / "model_card.json").read_text(encoding="utf-8"))
    with np.load(d / "lut.npz") as z:
        assert z["resid_od"].dtype == np.float32
        assert list(z["resid_od"].shape) == card["table_axes_shape"]
        for k, v in TABLE_AXES_S1.items():
            np.testing.assert_allclose(z[k], v)
    assert card["table"] == "S1" and card["engine"] == "a1_resid_nunes"
    assert card["trusted_tau_meas_max"] == 1.0 and "trusted_range_source" in card
    assert card["table_axis_sizes"] == {k: len(v) for k, v in TABLE_AXES_S1.items()}


def test_s1_curves_monotone():
    from sprayod.domain import Condition
    from sprayod.engine import Corrector

    corr = Corrector(_s1_dir())
    rng = np.random.default_rng(20261118)
    for ha, f, dia in zip(rng.uniform(0, 30, 20), rng.uniform(1, 8, 20), np.exp(rng.uniform(np.log(2.5), np.log(21.5), 20))):
        res = corr.correct(np.array([0.5]), Condition(float(ha), float(f), float(dia)))
        tau, curve = res.curve_od, res.curve_true
        assert np.all(np.diff(curve) >= 0), (ha, f, dia)
        assert curve[np.flatnonzero(tau == 0.0)[0]] == 0.0
        assert np.all((curve >= 0) & (curve <= 8))


def test_node_ratios_reuse_and_resume(tmp_path):
    from training.a2.export_s1 import node_ratios_for
    from training.experiments.physics_residual import COND

    reuse = tmp_path / "a1.csv"
    pd.DataFrame([(0.0, 2.0, 5.0, 0.5)], columns=[*COND, "R"]).to_csv(reuse, index=False)
    cache = tmp_path / "s1.csv"
    nodes = [(0.0, 2.0, 5.0), (10.0, 2.0, 5.0)]
    out = node_ratios_for(nodes, workers=1, cache=cache, reuse=(reuse,))
    assert out.loc[out[COND[0]] == 0.0, "R"].item() == 0.5  # reused, not recomputed
    r10 = out.loc[out[COND[0]] == 10.0, "R"].item()
    assert 0 < r10 < 1 and len(pd.read_csv(cache)) == 1  # only the missing node was computed
    again = node_ratios_for(nodes, workers=1, cache=cache, reuse=(reuse,))  # resumes: nothing new
    assert len(pd.read_csv(cache)) == 1 and again.loc[again[COND[0]] == 10.0, "R"].item() == pytest.approx(r10, rel=1e-12)
