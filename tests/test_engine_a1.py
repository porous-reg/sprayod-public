"""A1 engine: tau_true = assemble(tau/R + resid) with runtime Nunes R (Task 3).

Since A2 Task 11 the package ships the a2_mlp engine; the last A1 model (post-AL ET table, ac565e1)
is the fixture tests/data/a1_model. Engine-independent tests (R cache, flags, card checks) use the
shipped model."""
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


A1_MODEL = DATA / "a1_model"


@pytest.fixture(scope="module")
def a1_corrector():
    """The last A1 model (fixture, = git ac565e1 src/sprayod/models)."""
    return Corrector(model_dir=A1_MODEL)


@pytest.fixture(scope="module")
def shipped():
    return Corrector()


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

def test_engine_attr(a1_corrector, shipped):
    assert shipped.engine == "a2_mlp"
    assert a1_corrector.engine == "a1_resid_nunes" and a1_corrector.lut is not None and a1_corrector.mlp is None
    assert Corrector(model_dir=DATA / "v1_model").engine == "lut"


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


@pytest.fixture
def fresh_r_cache():
    a1._R_CACHE.clear()
    yield
    a1._R_CACHE.clear()


def test_r_cached(monkeypatch, fresh_r_cache):
    calls = []
    real = a1.nunes_ratio

    def counting(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(a1, "nunes_ratio", counting)
    c = Corrector()
    cond = Condition(10, 2.8, 7.0)
    c.correct(np.array([[[1.0]]]), cond)
    c.correct(np.array([[[2.0]]]), Condition(10.0 + 1e-12, 2.8, 7.0))  # same after rounding to 9 dp
    assert len(calls) == 1
    Corrector().correct(np.array([[[1.0]]]), cond)  # a new instance (web app: one per job) reuses R
    assert len(calls) == 1


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan"), float("inf")])
def test_invalid_r_raises(monkeypatch, fresh_r_cache, bad):
    monkeypatch.setattr(a1, "nunes_ratio", lambda *a: bad)
    with pytest.raises(RuntimeError, match=r"HA=10\.0.*d=7\.0"):
        Corrector().correct(np.array([[[1.0]]]), Condition(10, 2.8, 7.0))
    assert not a1._R_CACHE


def test_r_one_is_valid(monkeypatch, fresh_r_cache):
    monkeypatch.setattr(a1, "nunes_ratio", lambda *a: 1.0)
    assert a1.condition_ratio(0, 2.8, 7.0) == 1.0


@pytest.mark.parametrize("extra", [{"r_method": "other"}, {"theta_max_rad": 0.70}, {"theta_max_rad": None}])
def test_card_runtime_mismatch_raises(tmp_path, extra):
    c = Corrector(model_dir=_model_copy(tmp_path, **extra))
    with pytest.raises(RuntimeError, match="model card"):
        c.correct(np.array([[[1.0]]]), Condition(10, 2.8, 7.0))


def test_shipped_card_matches_runtime():
    import json
    from importlib import resources
    card = json.loads(resources.files("sprayod.models").joinpath("model_card.json").read_text(encoding="utf-8"))
    a1.check_card_matches_runtime(card)


@pytest.mark.parametrize("golden, model", [("golden_a1.csv", None), ("golden_a1_et.csv", "a1_model")])
def test_golden_a1(golden, model):
    """golden_a1.csv: shipped model (a2_mlp); golden_a1_et.csv: the A1 fixture (old golden_a1.csv of ac565e1)."""
    corr = Corrector(model_dir=None if model is None else DATA / model)
    df = pd.read_csv(DATA / golden)
    assert len(df) == 20 and sorted(df["diffuser_half_angle_deg"].unique()) == [0, 5, 10, 15, 20, 25, 30]
    for r in df.itertuples(index=False):
        cond = Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um)
        res = corr.correct(np.array([[[r.measured_od]]]), cond)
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


# --- FLAG_ABOVE_TRUSTED (V2b trusted range; inactive unless the card has the key) -------------

def _model_copy(tmp_path, **card_extra):
    import json
    import shutil
    from importlib import resources
    src = Path(str(resources.files("sprayod.models")))
    dst = tmp_path / "model"
    dst.mkdir()
    for f in src.iterdir():
        if f.suffix == ".npz":
            shutil.copy(f, dst / f.name)
    card = json.loads((src / "model_card.json").read_text(encoding="utf-8"))
    card.update(card_extra)
    card = {k: v for k, v in card.items() if v is not None}  # None removes a key
    (dst / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    return dst


def test_flag_above_trusted_bit_is_free():
    from sprayod.domain import FLAG_ABOVE_TRUSTED, FLAG_NAN, FLAG_SATURATED
    assert FLAG_ABOVE_TRUSTED == 8
    assert FLAG_ABOVE_TRUSTED not in (FLAG_OUT_OF_SUPPORT, FLAG_NAN, FLAG_SATURATED)


def test_shipped_card_trusted_range_from_v2d(shipped):
    from sprayod.domain import FLAG_ABOVE_TRUSTED
    assert shipped.trusted_tau_meas_max == 1.0  # V2e (V2c rule): only tau_meas bin 0-1 passes RMSE <= 0.1319
    res = shipped.correct(np.array([[[0.5, 1.0, 3.0, 7.0]]], np.float32), Condition(10, 2.8, 7.0))
    assert ((res.flags & FLAG_ABOVE_TRUSTED) != 0)[0, 0].tolist() == [False, False, True, True]


def test_flag_above_trusted_set_when_key_present(tmp_path):
    from sprayod.domain import FLAG_ABOVE_TRUSTED
    c = Corrector(model_dir=_model_copy(tmp_path, trusted_tau_meas_max=2.0))
    assert c.trusted_tau_meas_max == 2.0
    x = np.array([[[0.5, 2.0, 2.01, 3.0, np.nan]]], np.float32)
    res = c.correct(x, Condition(10, 2.8, 7.0))
    above = (res.flags & FLAG_ABOVE_TRUSTED) != 0
    assert above[0, 0].tolist() == [False, False, True, True, False]  # strictly greater; NaN never
    no_key = tmp_path / "no_key"
    no_key.mkdir()
    base = Corrector(model_dir=_model_copy(no_key, trusted_tau_meas_max=None)).correct(x, Condition(10, 2.8, 7.0))
    np.testing.assert_array_equal(res.tau_true, base.tau_true)  # values unchanged
    assert res.flag_fraction > base.flag_fraction


def test_flag_above_trusted_keeps_other_bits(tmp_path):
    from sprayod.domain import FLAG_ABOVE_TRUSTED
    c = Corrector(model_dir=_model_copy(tmp_path, trusted_tau_meas_max=1.0))
    res = c.correct(np.array([[[50.0]]], np.float32), Condition(10, 2.8, 7.0))
    assert res.flags[0, 0, 0] == FLAG_OUT_OF_SUPPORT | FLAG_ABOVE_TRUSTED
