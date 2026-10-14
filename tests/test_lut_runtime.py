import numpy as np
from scipy.interpolate import RegularGridInterpolator

from sprayod.domain import Condition


def test_curve_on_node_equals_table(lut, raw):
    tau, curve = lut.curve(Condition(10.0, 2.5, 6.287))
    i, j, k = 4, 6, int(np.where(np.isclose(raw["diameter_um"], 6.287))[0][0])
    assert np.array_equal(curve, raw["true_od"][i, j, k])
    assert np.array_equal(tau, raw["tau_meas"])


def test_curve_matches_reference_interpolator(lut, raw):
    cond = Condition(12.3, 2.83, 7.0)
    tau, curve = lut.curve(cond)
    X = np.column_stack(
        [np.full(tau.size, 12.3), np.full(tau.size, 2.83), np.full(tau.size, np.log(7.0)), tau]
    )
    ref = RegularGridInterpolator(
        (raw["half_angle_deg"], raw["n_eq"], np.log(raw["diameter_um"]), raw["tau_meas"]), raw["true_od"]
    )(X)
    assert np.max(np.abs(curve - ref)) <= 1e-5


def test_interpolated_curve_monotone(lut):
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = Condition(rng.uniform(0, 30), rng.uniform(1, 8), np.exp(rng.uniform(np.log(2.5), np.log(21.5))))
        assert np.all(np.diff(lut.curve(c)[1]) >= 0)


def test_curve_at_upper_edges(lut, raw):
    _, curve = lut.curve(Condition(30.0, 8.0, 21.5))
    assert np.array_equal(curve, raw["true_od"][-1, -1, -1])


def test_diameter_interpolated_in_log_space(lut, raw):
    d = raw["diameter_um"]
    k = 3
    gm = float(np.sqrt(d[k] * d[k + 1]))
    _, curve = lut.curve(Condition(10.0, 2.5, gm))
    expect = 0.5 * (raw["true_od"][4, 6, k].astype(np.float64) + raw["true_od"][4, 6, k + 1])
    assert np.max(np.abs(curve - expect)) <= 1e-6
