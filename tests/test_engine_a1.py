"""A1 engine: tau_true = assemble(tau/R + resid) with runtime Nunes R (Task 3)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sprayod import a1
from sprayod.a1 import assemble_curve, isotonic_increasing
from sprayod.domain import FLAG_OUT_OF_SUPPORT, Condition
from sprayod.engine import Corrector

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
TAU = np.round(np.arange(-0.2, 8.0001, 0.01), 4)


@pytest.fixture(scope="module")
def a1_dir():
    d = Path(os.environ.get("A1_MODEL_DIR", ROOT / "training" / "results" / "a1" / "models"))
    if not ((d / "lut.npz").is_file() and (d / "model_card.json").is_file()):
        pytest.skip("A1 model files not built; run python -m training.export_a1")
    return d


@pytest.fixture(scope="module")
def a1_corrector(a1_dir):
    return Corrector(model_dir=a1_dir)


# --- pure unit tests (no model files) ---------------------------------------

def test_isotonic_known():
    np.testing.assert_allclose(isotonic_increasing(np.array([1, 3, 2, 4.0])), [1, 2.5, 2.5, 4])


def test_isotonic_already_sorted_and_all_equal_pool():
    y = np.array([0.0, 1, 2, 3])
    np.testing.assert_array_equal(isotonic_increasing(y), y)
    np.testing.assert_allclose(isotonic_increasing(np.array([3.0, 2, 1])), [2, 2, 2])


def test_assemble_monotone():
    rng = np.random.default_rng(0)
    resid = rng.normal(0, 0.3, TAU.size)
    curve = assemble_curve(TAU, resid, 0.5)
    assert np.all(np.diff(curve) >= 0)
    assert curve.min() >= 0 and curve.max() <= 8
    assert abs(curve[TAU == 0.0][0]) <= 1e-6
    assert np.all(curve[TAU < 0] == 0)


def test_assemble_origin_line():
    # c = tau/R + 0.1: c(0) = 0.1 > 0 -> line on [0, m_c), m_c = first tau with c >= 0.5 (tau = 0.2 for R=0.5)
    curve = assemble_curve(TAU, np.full(TAU.size, 0.1), 0.5)
    i0 = int(np.flatnonzero(TAU == 0.0)[0])
    m = int(np.flatnonzero((TAU >= 0) & (TAU / 0.5 + 0.1 >= 0.5 - 1e-12))[0])
    cm = TAU[m] / 0.5 + 0.1
    np.testing.assert_allclose(curve[i0:m], cm * TAU[i0:m] / TAU[m], atol=1e-12)
    np.testing.assert_allclose(curve[m], cm)


def test_assemble_negative_origin_no_line():
    # c(0) <= 0: no line; tau<0 -> 0; isotonic + clip keeps c(0) = 0
    curve = assemble_curve(TAU, np.full(TAU.size, -0.05), 0.5)
    assert abs(curve[TAU == 0.0][0]) <= 1e-6
    np.testing.assert_allclose(curve[TAU > 0.2], np.clip(TAU[TAU > 0.2] / 0.5 - 0.05, 0, 8))


def test_assemble_clip_upper():
    curve = assemble_curve(TAU, np.zeros(TAU.size), 0.5)  # tau/R reaches 16
    assert curve.max() == 8.0


# --- model-dependent tests -----------------------------------------------------

def test_engine_attr(a1_corrector, corrector):
    assert a1_corrector.engine == "a1_resid_nunes"
    assert corrector.engine == "lut"


def _check_origin(corr, n):
    # Each new condition costs ~1.7 s (Nunes F table), each new diameter ~3 s more (Mie pdf).
    rng = np.random.default_rng(1)
    ds = [2.5, 5.0, 9.0, 14.0, 21.5]
    for k in range(n):
        cond = Condition(float(rng.uniform(0, 30)), float(rng.uniform(1, 8)), ds[k % len(ds)])
        res = corr.correct(np.zeros((1, 1, 1)), cond)
        i0 = np.flatnonzero(res.curve_od == 0.0)
        assert i0.size == 1
        assert abs(res.curve_true[i0[0]]) <= 1e-6, cond
        assert np.all(np.diff(res.curve_true) >= 0)
        assert res.curve_true.min() >= 0 and res.curve_true.max() <= 8


def test_a1_origin_zero_quick(a1_corrector):
    _check_origin(a1_corrector, 5)


@pytest.mark.slow
def test_a1_origin_zero(a1_corrector):
    _check_origin(a1_corrector, 30)  # ~50 s


def test_a1_out_of_support_flag(a1_corrector):
    res = a1_corrector.correct(np.array([[[7.5]]]), Condition(10, 2.8, 7.0))
    assert res.flags[0, 0, 0] & FLAG_OUT_OF_SUPPORT
    assert res.tau_true[0, 0, 0] <= 8


def test_r_cached(a1_dir, monkeypatch):
    calls = []
    real = a1.nunes_ratio

    def counting(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(a1, "nunes_ratio", counting)
    c = Corrector(model_dir=a1_dir)
    cond = Condition(10, 2.8, 7.0)
    c.correct(np.array([[[1.0]]]), cond)
    c.correct(np.array([[[2.0]]]), Condition(10.0 + 1e-12, 2.8, 7.0))  # same after rounding to 9 dp
    assert len(calls) == 1


def test_golden_a1(a1_corrector):
    df = pd.read_csv(DATA / "golden_a1.csv")
    assert len(df) == 20
    for r in df.itertuples(index=False):
        cond = Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um)
        res = a1_corrector.correct(np.array([[[r.measured_od]]]), cond)
        assert res.tau_true[0, 0, 0] == pytest.approx(r.pred, abs=1e-6)


def test_v1_card_still_loads():
    c = Corrector(model_dir=DATA / "v1_model")
    assert c.engine == "lut"
    df = pd.read_csv(DATA / "golden_v1.csv")
    assert len(df) == 20
    for r in df.itertuples(index=False):
        cond = Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um)
        res = c.correct(np.array([[[r.measured_od]]]), cond)
        assert res.tau_true[0, 0, 0] == pytest.approx(r.pred, abs=1e-4)
