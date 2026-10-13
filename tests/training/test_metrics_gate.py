import numpy as np
import pytest

from training.gate import gate
from training.metrics import metrics, monotonic_violation_rate


def test_metrics_perfect():
    m = metrics(np.array([0, 1, 2.0]), np.array([0, 1, 2.0]))
    assert m["rmse"] == 0 and m["within_0_25"] == 1.0


def test_metrics_keys_and_values():
    m = metrics(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 1.3, 2.0, 2.6]))
    assert set(m) == {"mae", "rmse", "r2", "bias", "p95_abs_error", "within_0_25", "within_0_50"}
    assert m["mae"] == pytest.approx(0.175)
    assert m["rmse"] == pytest.approx(np.sqrt((0.09 + 0.16) / 4))
    assert m["bias"] == pytest.approx(-0.025)
    assert m["within_0_25"] == pytest.approx(0.5)
    assert m["within_0_50"] == pytest.approx(1.0)


def test_gate_passes_within_ten_percent():
    r = {"hybrid": {"rmse": 0.10, "mae": 0.05},
         "lightgbm": {"rmse": 0.109, "mae": 0.054, "seconds_1e8": 90, "model_mb": 3}}
    assert gate(r) == "lightgbm"


@pytest.mark.parametrize("bad", [{"rmse": 0.111}, {"mae": 0.056}, {"seconds_1e8": 121}, {"model_mb": 21}])
def test_gate_fails_each_criterion(bad):
    lgb = {"rmse": 0.10, "mae": 0.05, "seconds_1e8": 90, "model_mb": 3} | bad
    assert gate({"hybrid": {"rmse": 0.10, "mae": 0.05}, "lightgbm": lgb}) == "lut"


def test_monotonic_rate_detects_dip():
    f = lambda X: np.where(np.isclose(X[:, 3], 2.0), 0.0, X[:, 3])
    rate = monotonic_violation_rate(f, np.array([[10, 2.8, 7.0]]), np.linspace(0, 4, 9))
    assert rate == pytest.approx(1 / 8)


def test_monotonic_rate_zero_for_identity_over_many_conditions():
    conds = np.array([[0, 1.0, 2.5], [30, 8.0, 21.5]])
    rate = monotonic_violation_rate(lambda X: X[:, 3], conds, np.linspace(0, 8, 17))
    assert rate == 0.0
