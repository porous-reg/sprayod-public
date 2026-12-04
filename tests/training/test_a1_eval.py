import numpy as np

from training.a1.evaluate import mass_closure, origin_bias


def test_mass_closure_known():
    true = np.array([1.0, 2.0, 3.0, 4.0])
    groups = np.array(["a", "a", "b", "b"])
    out = mass_closure(1.1 * true, true, groups)
    assert all(abs(v - 0.1) < 1e-12 for v in out["per_group"].values())
    assert abs(out["mean_abs"] - 0.1) < 1e-12
    assert abs(out["max_abs"] - 0.1) < 1e-12
    assert abs(out["pooled"] - 0.1) < 1e-12


def test_origin_bias_zero():
    axis = np.array([-0.2, 0.0, 0.5, 1.0])
    curves = {"x": (axis, np.array([0.0, 0.0, 0.4, 0.9])), "y": (axis, np.array([0.0, 0.0, 0.1, 0.2]))}
    out = origin_bias(curves)
    assert out["n_fired"] == 0 and out["max_c0"] == 0.0 and out["mean_c0"] == 0.0


def test_origin_bias_counts_positive():
    axis = np.array([-0.2, 0.0, 0.5])
    out = origin_bias({"x": (axis, np.array([0.0, 0.05, 0.4])), "y": (axis, np.array([0.0, 0.0, 0.4]))})
    assert out["n_fired"] == 1 and out["n"] == 2 and abs(out["max_c0"] - 0.05) < 1e-12
