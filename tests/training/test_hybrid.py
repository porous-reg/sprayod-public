import numpy as np
import pytest

from training.data import FEATURES, load_dataset, split_conditions


@pytest.fixture(scope="module")
def small_train():
    train, _ = split_conditions(load_dataset())
    keep = train["f_stop"].isin([1.0, 4.0, 8.0])
    return train[keep].reset_index(drop=True)


def test_fit_hybrid_small_run(small_train):
    from training.hybrid import fit_hybrid

    model = fit_hybrid(small_train, seed=5, n_splits=2, ensemble_size=1, max_epochs=3,
                       tree_estimators=10)
    assert 0.0 <= model.blend_weight <= 1.0
    X = small_train[FEATURES].to_numpy()[:7]
    p = model.predict(X)
    assert p.shape == (7,) and np.all((p >= 0) & (p <= 8))
    assert len(model.cv["fold_rmse"]) == 2
    assert np.isfinite(model.cv["oof"]).all()
