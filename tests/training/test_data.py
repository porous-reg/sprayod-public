from training.data import FEATURES, cv_folds, load_dataset, split_conditions


def test_dataset_counts():
    df = load_dataset()
    keys = df[FEATURES[:3]].drop_duplicates()
    assert len(keys) == 840 and len(df) == 14272
    assert df["diffuser_half_angle_deg"].max() == 30


def test_split_is_condition_level_and_stratified():
    train, test = split_conditions(load_dataset())
    k = lambda f: set(map(tuple, f[FEATURES[:3]].drop_duplicates().to_numpy()))
    assert k(train).isdisjoint(k(test))
    assert len(k(test)) == 168
    assert set(test["diffuser_half_angle_deg"]) == {0, 5, 10, 15, 20, 25, 30}


def test_split_is_reproducible():
    a, _ = split_conditions(load_dataset()); b, _ = split_conditions(load_dataset())
    assert a.equals(b)


def test_cv_folds_group_by_condition():
    train, _ = split_conditions(load_dataset())
    for tr, va in cv_folds(train):
        k = lambda idx: set(map(tuple, train.iloc[idx][FEATURES[:3]].drop_duplicates().to_numpy()))
        assert k(tr).isdisjoint(k(va))
