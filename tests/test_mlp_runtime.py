"""a2_mlp engine: numpy MLP residual (sprayod.mlp_runtime) + a1.assemble_curve (A2 Task 11)."""
import json
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from sprayod import a1
from sprayod.a1 import assemble_curve
from sprayod.domain import FLAG_ABOVE_TRUSTED, FLAG_NAN, FLAG_OUT_OF_SUPPORT, Condition, DomainError
from sprayod.engine import Corrector
from sprayod.mlp_runtime import MlpResidual, _silu

MODELS = Path(str(resources.files("sprayod.models")))
DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def mlp():
    return MlpResidual.load(MODELS / "mlp.npz")


@pytest.fixture(scope="module")
def shipped():
    return Corrector()


def _model_copy(tmp_path, card_extra=None, drop=()):
    dst = tmp_path / "model"
    dst.mkdir()
    for f in ("mlp.npz", "model_card.json"):
        if f not in drop:
            shutil.copy(MODELS / f, dst / f)
    if card_extra:
        card = json.loads((dst / "model_card.json").read_text(encoding="utf-8"))
        card.update(card_extra)
        (dst / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    return dst


def _random_inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 30, n), rng.uniform(1, 8, n), np.exp(rng.uniform(np.log(2.5), np.log(21.5), n)),
                         rng.uniform(-0.2, 8, n)])
    X[:8, 3] = [-0.2, 8.0, -0.2, 8.0, 0.0, 0.0, -0.2, 8.0]  # axis ends
    X[:4, :3] = [[0, 1, 2.5], [30, 8, 21.5], [30, 1, 2.5], [0, 8, 21.5]]  # domain corners
    return X, rng.uniform(0.05, 1.0, n)


# --- runtime unit tests ----------------------------------------------------------------------

def test_shipped_weights_shape_and_axis(mlp):
    assert mlp.n_members == 5 and len(mlp.W) == 4
    assert [w.shape[1:] for w in mlp.W] == [(6, 128), (128, 128), (128, 128), (128, 1)]
    assert all(w.dtype == np.float64 for w in mlp.W + mlp.b)
    ax = mlp.tau_axis
    assert ax.size == 411 and ax[0] == -0.2 and ax[-1] == 8.0 and np.count_nonzero(ax == 0.0) == 1
    np.testing.assert_allclose(np.diff(ax), 0.02, atol=1e-9)


def test_predict_float64_finite_incl_axis_ends(mlp):
    X, R = _random_inputs(500)
    r = mlp.predict(X, R)
    assert r.shape == (500,) and r.dtype == np.float64 and np.all(np.isfinite(r))


def test_predict_matches_manual_forward(mlp):
    X, R = _random_inputs(50, seed=3)
    Z = np.column_stack([X[:, 0] / 30, (X[:, 1] - 1) / 7, (np.log(X[:, 2]) - np.log(2.5)) / (np.log(21.5) - np.log(2.5)),
                         X[:, 3] / 8, R, X[:, 3] / R / 8])
    outs = []
    for e in range(mlp.n_members):
        h = Z
        for i, (w, b) in enumerate(zip(mlp.W, mlp.b)):
            h = h @ w[e] + b[e, 0]
            if i < len(mlp.W) - 1:
                h = h / (1 + np.exp(-h))
        outs.append(h[:, 0])
    np.testing.assert_allclose(mlp.predict(X, R), np.mean(outs, axis=0) * mlp.sd + mlp.mu, rtol=0, atol=1e-12)


def test_silu_stable():
    x = np.array([-1000.0, -50.0, 0.0, 1.0, 50.0, 1000.0])
    with np.errstate(all="raise"):
        y = _silu(x)
    np.testing.assert_allclose(y, [0, -50 / (1 + np.exp(50)), 0, 1 / (1 + np.exp(-1)), 50, 1000], atol=1e-12)


def test_bad_weight_shapes_raise():
    W = [np.zeros((5, 6, 4)), np.zeros((5, 3, 1))]
    b = [np.zeros((5, 1, 4)), np.zeros((5, 1, 1))]
    with pytest.raises(ValueError, match="layer 1"):
        MlpResidual(W, b, 0, 1, 0, 1, np.zeros(1))
    with pytest.raises(ValueError):
        MlpResidual([], [], 0, 1, 0, 1, np.zeros(1))


def test_runtime_does_not_import_torch():
    code = "import sys, sprayod.engine, sprayod.mlp_runtime; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --- engine ------------------------------------------------------------------------------------

def test_engine_uses_mlp(shipped):
    assert shipped.engine == "a2_mlp" and shipped.lut is None and shipped.mlp is not None
    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    assert shipped.model_sha256 == card["model_sha256"]


def test_curve_is_assembled_mlp_residual(shipped):
    cond = Condition(10, 2.8, 7.0)
    axis, curve = shipped._curve(cond)
    R = shipped._ratio(cond)
    np.testing.assert_array_equal(axis, shipped.mlp.tau_axis)
    np.testing.assert_array_equal(curve, assemble_curve(axis, shipped.mlp.curve_resid(10, 2.8, 7.0, R), R))
    res = shipped.correct(np.array([[[0.3, 1.7]]], np.float32), cond)
    np.testing.assert_array_equal(res.tau_true[0, 0], np.interp(np.float32([0.3, 1.7]), axis, curve).astype(np.float32))


def _check_curves(corr, conds):
    for cond in conds:
        res = corr.correct(np.zeros((1, 1, 1)), cond)
        i0 = np.flatnonzero(res.curve_od == 0.0)
        assert i0.size == 1
        assert abs(res.curve_true[i0[0]]) <= 1e-6, cond  # c(0) = 0 after assembly
        assert np.all(np.diff(res.curve_true) >= 0), cond  # monotone
        assert res.curve_true.min() >= 0 and res.curve_true.max() <= 8
        assert np.all(res.curve_true[res.curve_od < 0] == 0)


def _random_conditions(n, seed):
    rng = np.random.default_rng(seed)
    return [Condition(float(rng.uniform(0, 30)), float(rng.uniform(1, 8)),
                      float(np.exp(rng.uniform(np.log(2.5), np.log(21.5))))) for _ in range(n)]


def test_monotone_origin_quick(shipped):
    _check_curves(shipped, _random_conditions(5, 11))  # ~1.4 s per new condition (Nunes R)


@pytest.mark.slow
def test_monotone_origin_200_conditions(shipped):
    _check_curves(shipped, _random_conditions(200, 20261120))  # ~4-5 min


def test_flags_unchanged_for_mlp(shipped):
    res = shipped.correct(np.array([[[np.nan, 0.5, 3.0, 50.0]]], np.float32), Condition(10, 2.8, 7.0))
    f = res.flags[0, 0]
    assert f[0] == FLAG_NAN and f[1] == 0 and f[2] == FLAG_ABOVE_TRUSTED
    assert f[3] == FLAG_OUT_OF_SUPPORT | FLAG_ABOVE_TRUSTED
    assert np.isnan(res.tau_true[0, 0, 0]) and np.isfinite(res.tau_true[0, 0, 1:]).all()


def test_domain_checked_before_model(shipped, monkeypatch):
    def boom(*a):
        raise AssertionError("R must not be computed for an out-of-domain condition")

    monkeypatch.setattr(a1, "nunes_ratio", boom)
    monkeypatch.setattr(a1, "_R_CACHE", {})
    with pytest.raises(DomainError):
        shipped.correct(np.zeros((1, 1, 1)), Condition(35, 2.8, 7.0))
    with pytest.raises(DomainError):
        shipped.correct(np.zeros((1, 1, 1)), Condition(10, 2.8, 30.0))


def test_missing_mlp_npz_raises(tmp_path):
    d = _model_copy(tmp_path, drop=("mlp.npz",))
    with pytest.raises(FileNotFoundError, match=r"a2_mlp.*mlp\.npz"):
        Corrector(model_dir=d)


def test_model_sha_mismatch_raises(tmp_path):
    with pytest.raises(RuntimeError, match="model_sha256"):
        Corrector(model_dir=_model_copy(tmp_path, {"model_sha256": "0" * 64}))


def test_model_sha_missing_raises(tmp_path):
    with pytest.raises(RuntimeError, match="needs model_sha256"):
        Corrector(model_dir=_model_copy(tmp_path, {"model_sha256": None}))


def test_tau_axis_mismatch_raises(tmp_path):
    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="tau_axis"):
        Corrector(model_dir=_model_copy(tmp_path, {"tau_axis": {**card["tau_axis"], "n": 821}}))


def test_old_cards_still_load():
    a1c = Corrector(model_dir=DATA / "a1_model")
    assert a1c.engine == "a1_resid_nunes" and a1c.mlp is None
    v1 = Corrector(model_dir=DATA / "v1_model")
    assert v1.engine == "lut" and v1.mlp is None
    for c in (a1c, v1):
        assert np.isfinite(c.correct(np.array([[[0.5]]]), Condition(10, 2.8, 7.0)).tau_true).all()
