"""Task 3 (V4): Nunes model on our 840 conditions vs sprayod LUT."""
import numpy as np
import pytest

from training.data import FEATURES, load_dataset
from training.nunes.compare import LUT_NPZ, evaluate, nunes_ratios

needs_lut_table = pytest.mark.skipif(not LUT_NPZ.exists(),
                                     reason="git-ignored training/results/lut_v1_eval_table.npz is missing")

COLS = ["diffuser_half_angle_deg", "f_stop", "droplet_diameter_um", "omega_c_deg", "g", "h", "ratio"]


@pytest.mark.slow
def test_ratios_shape_and_range():
    cond = load_dataset()[FEATURES[:3]].drop_duplicates().reset_index(drop=True)
    r = nunes_ratios(cond, "cone")
    assert len(r) == 840 and list(r.columns) == COLS
    ha0 = r[r["diffuser_half_angle_deg"] == 0]
    assert (ha0["g"] == 1.0).all()
    assert ((ha0["ratio"] > 0) & (ha0["ratio"] <= 1)).all()


def test_ratios_small_subset_all_illuminations():
    cond = load_dataset()[FEATURES[:3]].drop_duplicates()
    cond = cond[(cond["droplet_diameter_um"] == 21.5) & (cond["f_stop"].isin([1.0, 8.0]))
                & (cond["diffuser_half_angle_deg"].isin([0, 30]))].reset_index(drop=True)
    out = {ill: nunes_ratios(cond, ill) for ill in ("cone", "pyramid", "pyramid_tan")}
    for ill, r in out.items():
        assert list(r.columns) == COLS and len(r) == 4
    at30 = lambda r: r[(r["diffuser_half_angle_deg"] == 30) & (r["f_stop"] == 1.0)]["ratio"].item()
    assert at30(out["cone"]) == pytest.approx(0.272, abs=0.002)
    assert at30(out["pyramid"]) == pytest.approx(0.227, abs=0.002)
    assert at30(out["pyramid_tan"]) == pytest.approx(0.178, abs=0.002)
    with pytest.raises(ValueError):
        nunes_ratios(cond, "disc")


@needs_lut_table
def test_evaluate_dry_run():
    r = evaluate(dry_run=True, max_conditions=6)
    assert set(r) >= {"holdout", "all_conditions", "low_od_consistency", "invalid_ratio_count",
                      "runtime_s", "sprayod_lut_check"}
    ho = r["holdout"]
    assert set(ho["nunes"]) == {"cone", "pyramid", "pyramid_tan"}
    n_rows = ho["rows"]
    assert ho["sprayod_lut"]["overall"]["rows"] == n_rows
    for ill in ("cone", "pyramid", "pyramid_tan"):
        assert ho["nunes"][ill]["overall"]["rows"] == n_rows   # identical rows
        assert set(ho["nunes"][ill]["by_true_od"]) <= {"0_1", "1_2", "2_4", "4_8"}
        assert "median_abs_diff" in r["low_od_consistency"][ill]["overall"]
        assert set(ho["nunes"][ill]["by_half_angle_true_od_le2"]) <= set(ho["nunes"][ill]["by_half_angle"])


@needs_lut_table
def test_drop_conditions_and_excl_blocks():
    from training.nunes.compare import ANOMALOUS_CONDITIONS, drop_conditions
    df = load_dataset()
    out = drop_conditions(df)
    assert len(df) - len(out) == 17 and len(ANOMALOUS_CONDITIONS) == 1
    assert len(drop_conditions(df, ())) == len(df)
    r = evaluate(dry_run=True, max_conditions=4)
    assert {"all_conditions_excl", "low_od_consistency_excl", "excluded_conditions"} <= set(r)
    assert r["excluded_in_holdout"] == 0
    assert "gt0_1" in r["holdout"]["sprayod_lut"]["by_true_od_extra"]
