import lightgbm
import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor

from training.data import FEATURES, TARGET, load_dataset, split_conditions
from training.models import fit_extra_trees, fit_lightgbm, grouped_inner_split, tune_lightgbm


@pytest.fixture(scope="module")
def small_train():
    train, _ = split_conditions(load_dataset())
    keep = train["f_stop"].isin([1.0, 4.0, 8.0])
    return train[keep].reset_index(drop=True)


def _keys(frame):
    return set(map(tuple, frame[FEATURES[:3]].drop_duplicates().to_numpy()))


def test_grouped_inner_split_is_condition_disjoint(small_train):
    fit_idx, val_idx = grouped_inner_split(small_train, seed=1)
    assert len(fit_idx) + len(val_idx) == len(small_train)
    assert _keys(small_train.iloc[fit_idx]).isdisjoint(_keys(small_train.iloc[val_idx]))


def test_fit_extra_trees_predicts_numpy(small_train):
    m = fit_extra_trees(small_train, seed=3, n_estimators=20)
    assert isinstance(m, ExtraTreesRegressor)
    p = m.predict(small_train[FEATURES].to_numpy()[:5])
    assert p.shape == (5,)


def test_fit_lightgbm_with_params_returns_booster(small_train):
    b = fit_lightgbm(small_train, seed=3, params={"num_leaves": 15, "learning_rate": 0.1})
    assert isinstance(b, lightgbm.Booster)
    p = b.predict(small_train[FEATURES].to_numpy())
    assert np.sqrt(np.mean((p - small_train[TARGET].to_numpy()) ** 2)) < 0.5


def test_fit_lightgbm_is_reproducible(small_train):
    params = {"num_leaves": 15, "learning_rate": 0.1}
    X = small_train[FEATURES].to_numpy()[:50]
    a = fit_lightgbm(small_train, seed=3, params=params).predict(X)
    b = fit_lightgbm(small_train, seed=3, params=params).predict(X)
    np.testing.assert_array_equal(a, b)


def test_tune_lightgbm_reports_grid(small_train):
    best, grid = tune_lightgbm(
        small_train, seed=3, num_leaves=(7, 15), learning_rates=(0.1,), n_splits=3
    )
    assert len(grid) == 2
    assert best["num_leaves"] in (7, 15) and best["learning_rate"] == 0.1
    chosen = min(grid, key=lambda r: r["cv_rmse_mean"])
    assert best["num_leaves"] == chosen["num_leaves"]
    assert len(chosen["cv_rmse_folds"]) == 3
