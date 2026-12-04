import time

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from sprayod import engine
from sprayod.domain import FLAG_NAN, FLAG_OUT_OF_SUPPORT, Condition, DomainError


def test_golden_v1_rows():
    """v1 LUT engine kept for rollback: v1 model files in tests/data/v1_model."""
    corrector = engine.Corrector(model_dir=Path(__file__).parent / "data" / "v1_model")
    path = Path(__file__).parent / "data" / "golden_v1.csv"
    df = pd.read_csv(path)
    assert len(df) == 20
    for r in df.itertuples(index=False):
        cond = Condition(r.diffuser_half_angle_deg, r.f_stop, r.droplet_diameter_um)
        res = corrector.correct(np.array([[[r.measured_od]]]), cond)
        assert res.tau_true[0, 0, 0] == pytest.approx(r.pred, abs=1e-4)


def test_nan_and_support_flags(corrector):
    res = corrector.correct(np.array([[[np.nan, 0.5, 50.0]]], np.float32), Condition(10, 2.8, 7.0))
    assert res.flags[0, 0, 0] & FLAG_NAN and np.isnan(res.tau_true[0, 0, 0])
    assert res.flags[0, 0, 2] & FLAG_OUT_OF_SUPPORT and res.flags[0, 0, 1] == 0
    assert res.tau_true.dtype == np.float32 and res.flags.dtype == np.uint8
    assert res.flag_fraction == pytest.approx(2 / 3)


def test_tau_axis_edges(corrector):
    res = corrector.correct(np.array([[[-5.0, 8.0, 100.0]]], np.float32), Condition(10, 2.8, 7.0))
    assert np.isfinite(res.tau_true).all()


def test_engine_blocks_out_of_domain(corrector):
    with pytest.raises(DomainError):
        corrector.correct(np.zeros((1, 2, 2), np.float32), Condition(35, 2.8, 7.0))


def test_model_sha256(corrector):
    assert len(corrector.model_sha256) == 64


def test_engine_processes_in_chunks(corrector, monkeypatch):
    sizes = []
    real = np.interp

    def spy(x, xp, fp, *a, **k):
        sizes.append(np.asarray(x).size)
        return real(x, xp, fp, *a, **k)

    monkeypatch.setattr(engine.np, "interp", spy)
    tau = np.random.default_rng(0).uniform(0, 2, (40, 8, 8)).astype(np.float32)
    res = corrector.correct(tau, Condition(10, 2.8, 7.0), chunk_frames=16)
    assert res.tau_true.shape == tau.shape
    assert sizes and max(sizes) <= 16 * 8 * 8


@pytest.mark.slow
def test_speed_1e8_pixels(corrector):
    tau = np.random.default_rng(1).uniform(0, 3, (400, 512, 512)).astype(np.float32)
    t = time.perf_counter()
    corrector.correct(tau, Condition(10, 2.8, 7.0))
    dt = time.perf_counter() - t
    print(f"SPEED_1E8 {dt:.1f} s")
    assert dt <= 120


def test_small_negative_od_is_not_out_of_support(corrector):
    from sprayod.domain import SUPPORT_LOWER_TOL

    assert SUPPORT_LOWER_TOL == 0.25
    cond = Condition(10, 2.8, 7.0)
    lo, hi = corrector.domain.support(cond)
    assert lo == pytest.approx(0.0)  # every card condition has measured_od_min 0
    tau = np.array([[[-0.01, -0.2, -0.5, hi + 0.01, hi, lo - 0.25]]], np.float32)
    f = corrector.correct(tau, cond).flags[0, 0] & FLAG_OUT_OF_SUPPORT
    assert f.tolist() == [0, 0, FLAG_OUT_OF_SUPPORT, FLAG_OUT_OF_SUPPORT, 0, 0]
