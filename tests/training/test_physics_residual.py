import numpy as np
import pandas as pd
import pytest

from training.experiments.physics_residual import (
    SPECS, TARGETS, design, fit_et_candidate, gap_conditions, lookup_ratio)


@pytest.mark.parametrize("name", list(TARGETS))
def test_target_round_trip(name):
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 8, 50)
    m = rng.uniform(0, 4, 50)
    n = m / rng.uniform(0.15, 1.0, 50)
    t = TARGETS[name].encode(y, m, n)
    assert np.all(np.isfinite(t))
    assert np.allclose(TARGETS[name].decode(t, m, n), y)


def test_mult_target_finite_at_zero():
    z = np.zeros(3)
    assert np.allclose(TARGETS["mult_naive"].encode(z, z, z), 1.0)


def _synthetic():
    rows = []
    rng = np.random.default_rng(1)
    for ha in (0.0, 10.0):
        for fs in (1.0, 2.0, 3.0, 4.0, 5.0):
            for d in (2.5, 3.4, 4.623):
                R = 0.9 - 0.02 * ha - 0.05 * fs / 5
                for tau in np.arange(0, 8.01, 0.5):
                    rows.append((ha, fs, d, R * tau * (1 - 0.02 * tau) + rng.normal(0, 1e-3), tau, R))
    df = pd.DataFrame(rows, columns=["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um",
                                     "measured_od", "true_od", "R"])
    ratios = df[["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um", "R"]].drop_duplicates()
    return df.drop(columns="R"), ratios.reset_index(drop=True)


def test_lookup_and_design():
    df, ratios = _synthetic()
    X = df.iloc[[0, 40, 200]][["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um",
                               "measured_od"]].to_numpy(float)
    R = lookup_ratio(X, ratios)
    Z, naive = design(X, R, ("R", "naive"))
    assert Z.shape == (3, 6) and np.allclose(naive, X[:, 3] / R)
    with pytest.raises(KeyError):
        lookup_ratio(np.array([[99.0, 1.0, 2.5, 0.1]]), ratios)


@pytest.mark.parametrize("spec", ["A_baseline", "B_mult", "C_add", "D_feature"])
def test_et_candidate_small_fit(spec):
    df, ratios = _synthetic()
    model = fit_et_candidate(df, ratios, SPECS[spec], seed=3, n_estimators=10, n_splits=2)
    X = df[["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um", "measured_od"]].to_numpy(float)
    p = model.predict(X[:9])
    assert p.shape == (9,) and np.all((p >= 0) & (p <= 8))
    assert len(model.cv["fold_rmse"]) == 2


def test_gap_conditions():
    test = pd.DataFrame({"diffuser_half_angle_deg": [0.0, 0.0, 0.0], "f_stop": [1.0, 1.0, 2.0],
                         "droplet_diameter_um": [6.287, 8.549, 6.287]})
    assert gap_conditions(test) == {(0.0, 1.0, 6.287), (0.0, 1.0, 8.549)}
