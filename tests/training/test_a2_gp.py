"""S2: smooth GP residual model (training.a2.gp.ResidualGP).

Residual target t = tau_true - tau_meas / R (R = Nunes pyramid_tan ratio of the condition).
"""
import numpy as np
import pytest

from training.data import load_dataset
from training.experiments.physics_residual import load_ratios, lookup_ratio

torch = pytest.importorskip("torch")

# fixed condition of the smoothness test: a training grid node (HA 10, N_eq 3.0) at tau_meas 1.0
SMOOTH_HA, SMOOTH_NEQ, SMOOTH_TAU = 10.0, 3.0, 1.0
# a V2b condition (training/results/v2b/v2b_runs.json, cond B01) and the nearest grid node
V2B_COND = (6.0, 7.31, 4.419)
GRID_COND = (5.0, 7.0, 4.623)


@pytest.fixture(scope="module")
def data():
    return load_dataset(), load_ratios()


@pytest.fixture(scope="module")
def gp(data):
    from training.a2.gp import ResidualGP

    df, ratios = data
    return ResidualGP().fit(df, ratios)


def _d_sweep(n: int = 200) -> np.ndarray:
    d = np.exp(np.linspace(np.log(2.5), np.log(21.5), n))
    X = np.column_stack([np.full(n, SMOOTH_HA), np.full(n, SMOOTH_NEQ), d, np.full(n, SMOOTH_TAU)])
    return X


def _max_over_local_median_step(y: np.ndarray, half: int = 10) -> float:
    """max_i |dy_i| / median(|dy_j|, |j - i| <= half); inf where that median is 0 (a flat run)."""
    s = np.abs(np.diff(y))
    med = np.array([np.median(s[max(0, i - half):i + half + 1]) for i in range(len(s))])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(med > 0, s / med, np.inf)
    return float(r.max())


def test_gp_smooth_in_d(gp, data):
    """Residual vs d (200 log-spaced points, 2.5-21.5 um) at a fixed condition has no jump > 3x the median step.

    "Median step" is the median |step| of the 21 steps centred on each step (local), not of the
    whole sweep: a smooth curve that is steeper at small d than elsewhere has a global
    max/median of 4.2 here (S2 GP, largest step at d = 2.5 um, max |second difference| only
    0.19 x the median step), so the global ratio flags curvature, not jumps. Local max/median:
    S2 GP 1.76.

    R is held at the grid-node value of (HA 10, N_eq 3.0, d 2.5) so the sweep tests the model in d
    alone (the exact Nunes R oscillates in d by Mie ripples; the runtime adds it exactly).
    ET-C (SPECS["C_add"], 350 trees, seed SEED, all rows) fails the same check, measured
    2026-11-18: global max/median step = 11.8 (max 2.6e-3, median 2.2e-4); local = inf (26 of 199
    steps are exactly 0: piecewise constant in d, the jumps sit at the split thresholds).
    """
    _, ratios = data
    R0 = float(lookup_ratio(np.array([[SMOOTH_HA, SMOOTH_NEQ, 2.5, 0.0]]), ratios)[0])
    X = _d_sweep()
    y = gp.predict(X, R=np.full(len(X), R0))
    assert np.all(np.isfinite(y))
    ratio = _max_over_local_median_step(y)
    assert ratio <= 3.0, f"max step / local median step = {ratio:.2f}"


def test_gp_std_positive_offgrid(gp, data):
    """Predictive std at a V2b (off-grid) condition is above the std at a training grid node."""
    df, ratios = data
    tau = np.array([0.5, 1.0, 2.0])
    Xg = np.column_stack([np.tile(GRID_COND, (3, 1)), tau])
    Xv = np.column_stack([np.tile(V2B_COND, (3, 1)), tau])
    sg, sv = gp.predict_std(Xg), gp.predict_std(Xv)
    assert np.all(sg > 0) and np.all(np.isfinite(sv))
    assert np.all(sv > sg), (sv, sg)


def test_gp_save_load(gp, tmp_path):
    from training.a2.gp import ResidualGP

    X = np.array([[V2B_COND[0], V2B_COND[1], V2B_COND[2], 1.0], [*GRID_COND, 2.0]])
    gp.save(tmp_path / "gp")
    g2 = ResidualGP.load(tmp_path / "gp")
    np.testing.assert_allclose(g2.predict(X), gp.predict(X), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(g2.predict_std(X), gp.predict_std(X), rtol=1e-5, atol=1e-8)


@pytest.mark.slow
def test_gp_grouped_cv(data):
    """Grouped (by condition) 5-fold CV RMSE of tau_true = tau_meas / R + GP residual, clipped [0, 8], <= 0.12."""
    from training.a2.gp import grouped_cv

    df, ratios = data
    res = grouped_cv(df, ratios)
    assert res["rmse"] <= 0.12, f"grouped 5-fold CV RMSE = {res['rmse']:.4f} (by bin {res['by_bin']})"
