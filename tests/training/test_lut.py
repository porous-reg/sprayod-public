import numpy as np
import pandas as pd
import pytest

from training.lut import (
    TABLE_AXES,
    build_table,
    enforce_monotone,
    support_mask,
    support_table,
    table_predict,
)


def test_axes_shapes():
    assert [len(TABLE_AXES[k]) for k in ("half_angle_deg", "n_eq", "diameter_um", "tau_meas")] == [13, 29, 15, 411]
    d = TABLE_AXES["diameter_um"]
    assert np.isclose(d[1], np.sqrt(2.5 * 3.4)) and d[-1] == 21.5
    assert np.all(np.diff(d) > 0)
    assert TABLE_AXES["tau_meas"][0] == -0.2 and TABLE_AXES["tau_meas"][-1] == 8.0


def test_build_table_identity_predict():
    t = build_table(lambda X: X[:, 3])
    assert t.shape == (13, 29, 15, 411) and t.dtype == np.float32
    assert np.allclose(t[3, 5, 7], TABLE_AXES["tau_meas"])


def test_build_table_axis_order_and_batching():
    calls = []

    def predict(X):
        calls.append(len(X))
        return X[:, 0] + 10 * X[:, 1] + 100 * X[:, 2]

    t = build_table(predict, batch=1_000_000)
    assert max(calls) <= 1_000_000 and sum(calls) == 13 * 29 * 15 * 411
    a = TABLE_AXES
    assert t[4, 6, 9, 100] == pytest.approx(
        a["half_angle_deg"][4] + 10 * a["n_eq"][6] + 100 * a["diameter_um"][9], rel=1e-6
    )


def test_enforce_monotone():
    t = np.zeros((1, 1, 1, 5), np.float32); t[0, 0, 0] = [0, 2, 1, 3, 4]
    out = enforce_monotone(t)[0, 0, 0]
    assert np.all(np.diff(out) >= 0) and out[1] == out[2] == 1.5


def test_enforce_monotone_keeps_shape_dtype_and_monotone_input():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.random((2, 3, 4, 20)), axis=-1).astype(np.float32)
    out = enforce_monotone(t)
    assert out.shape == t.shape and out.dtype == np.float32
    assert np.array_equal(out, t)


def test_table_predict_on_nodes_and_log_midpoint():
    t = build_table(lambda X: np.log(X[:, 2]))       # value = log(d), linear in log space
    X = np.array([[5.0, 2.0, np.sqrt(2.5 * 3.4), 1.0]])
    assert table_predict(t, TABLE_AXES, X)[0] == pytest.approx(np.log(np.sqrt(2.5 * 3.4)), abs=1e-6)


def test_table_predict_tau_edges_clamp():
    t = build_table(lambda X: X[:, 3])
    X = np.array([[0.0, 1.0, 2.5, -1.0], [0.0, 1.0, 2.5, 8.0], [0.0, 1.0, 2.5, 9.5]])
    p = table_predict(t, TABLE_AXES, X)
    assert p == pytest.approx([-0.2, 8.0, 8.0], abs=1e-6)


def test_support_mask():
    frame = pd.DataFrame({
        "diffuser_half_angle_deg": [0, 0, 0, 5, 5],
        "f_stop": [1.0, 1.0, 1.0, 2.0, 2.0],
        "droplet_diameter_um": [2.5, 2.5, 2.5, 3.4, 3.4],
        "measured_od": [0.1, 0.5, 1.2, 0.0, 2.0],
    })
    sup = support_table(frame)
    assert len(sup) == 2
    X = np.array([
        [0, 1.0, 2.5, 0.1],   # on min edge -> in
        [0, 1.0, 2.5, 1.3],   # above max -> out
        [5, 2.0, 3.4, 1.0],   # inside -> in
        [5, 2.0, 3.4, -0.01], # below min -> out
    ])
    assert support_mask(X, sup).tolist() == [True, False, True, False]
    assert support_mask(frame, sup).all()


def test_eval_uses_train_fit_only(monkeypatch):
    import training.lut_eval as lut_eval

    recorded = {}

    class FakeModel:
        def predict(self, X):
            return np.clip(np.asarray(X)[:, 3] * 1.1, 0.0, 8.0)

    def fake_fit(train, seed, **kwargs):
        recorded["rows"] = len(train)
        recorded["seed"] = seed
        return FakeModel()

    monkeypatch.setattr(lut_eval, "fit_hybrid", fake_fit)
    result = lut_eval.evaluate(dry_run=True)
    assert recorded == {"rows": 11416, "seed": 20260913}
    assert result["fitted_rows"] == 11416
    assert {"0", "0.01", "0.05"} <= set(result["monotonic"]["lut"])
    assert result["monotonic"]["lut"]["0"]["all"] == 0.0
    assert {"hybrid_holdout", "lut_holdout", "ratio_rmse", "ratio_mae", "accepted",
            "interp_vs_hybrid"} <= set(result)
