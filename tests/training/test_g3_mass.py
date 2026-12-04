import math

import numpy as np
import pytest

from training import g3_mass as g


def test_paper_constant_reproduces_appendix_threshold():
    # Hwang Appendix p.19: tau = 0.081 <-> PLV 0.2e-3 mm3/mm2 at 7 um
    assert g.tau_from_plv(0.2e-3, g.C_EXT_PAPER_MM2, 7.0) == pytest.approx(0.081, abs=5e-4)


def test_plv_tau_roundtrip_and_volume():
    assert g.droplet_volume_mm3(7.0) == pytest.approx(math.pi * 0.007**3 / 6)
    x = np.array([0.0, 1e-4, 3e-2])
    np.testing.assert_allclose(g.plv_from_tau(g.tau_from_plv(x, 5e-5, 9.0), 5e-5, 9.0), x)


def test_mie_c_ext_7um():
    q = g.c_ext_mie_mm2(7.0) / (math.pi * 0.007**2 / 4)
    assert 1.8 < q < 2.2


def test_mass():
    # 1000 mm (sum of PLV over pixels) * 0.191^2 mm2 * 0.69 mg/mm3
    assert g.mass_mg(1000.0, 0.69) == pytest.approx(1000 * 0.191**2 * 0.69)


def test_time_axis():
    t = g.cell_times_ms(400)
    assert t[18] == 0.0
    assert t[19] == pytest.approx(1e3 / 67200)


@pytest.mark.parametrize("shape", ["linear", "trapezoid"])
def test_injected_mass_limits(shape):
    t = np.array([-0.1, 0.0, 0.78, 1.0, 5.0])
    m = g.injected_mass_mg(t, shape)
    np.testing.assert_allclose(m, [0, 0, 10, 10, 10], atol=1e-9)
    tt = np.linspace(0, 0.78, 500)
    assert np.all(np.diff(g.injected_mass_mg(tt, shape)) >= 0)


def test_injected_mass_linear_mid_and_trapezoid_shape():
    assert g.injected_mass_mg(0.39) == pytest.approx(5.0)
    assert g.injected_mass_mg(0.39, "trapezoid") == pytest.approx(5.0)  # symmetric profile
    # trapezoid rises slower at the start
    assert g.injected_mass_mg(0.05, "trapezoid") < g.injected_mass_mg(0.05)
    r = 10.0 / 680.0
    assert g.injected_mass_mg(0.1, "trapezoid") == pytest.approx(r * 100 / 2)
    assert g.injected_mass_mg(0.1, "linear", t_soi_ms=0.05) == pytest.approx(10 * 50 / 780)


def test_soi_cell():
    rng = np.random.default_rng(0)
    x = 4.8 + 0.01 * rng.standard_normal(40)
    x[0] = 5.2  # outlier cell 0 is outside the base window
    x[19:] += np.linspace(0.2, 50, 21)
    assert g.soi_cell(x) == 19


def test_peak_ratio_ignores_early_times():
    t = np.array([0.0, 0.05, 0.1, 0.5, 1.0])
    mi = np.array([0.0, 0.6, 1.3, 6.4, 10.0])
    ml = np.array([0.0, 5.0, 1.0, 3.2, 4.0])
    r, tp = g.peak_ratio(t, ml, mi)
    assert tp == 0.1 and r == pytest.approx(1.0 / 1.3)


def test_half_angle():
    assert g.half_angle_deg_from_full_mrad(69.3) == pytest.approx(1.9853, abs=1e-4)


# ---------------------------------------------------------------- flags and ECN ROI (2026-11-17)
def test_invalid_mask_excludes_above_trusted_bit():
    from sprayod.domain import FLAG_ABOVE_TRUSTED, FLAG_NAN, FLAG_OUT_OF_SUPPORT, FLAG_SATURATED
    from training.g3_mass.run import above_trusted_mask, invalid_mask

    f = np.array([0, FLAG_ABOVE_TRUSTED, FLAG_OUT_OF_SUPPORT, FLAG_NAN, FLAG_SATURATED,
                  FLAG_OUT_OF_SUPPORT | FLAG_ABOVE_TRUSTED], dtype=np.uint8)
    np.testing.assert_array_equal(invalid_mask(f), [False, False, True, True, True, True])
    np.testing.assert_array_equal(above_trusted_mask(f), [False, True, False, False, False, True])


def test_process_keeps_above_trusted_pixels_corrected():
    # tau 0.5 (trusted), 2.0 (bit 8 only), 50 (out of support): only the last stays uncorrected
    from sprayod.engine import Corrector
    from training.g3_mass import run

    corr = Corrector()
    k = g.C_EXT_PAPER_MM2 / g.droplet_volume_mm3(7.0)
    tau = np.zeros((25, 4, 60), dtype=np.float32)
    tau[19:, 0, 5:] = 0.5
    tau[19:, 1, 5:] = 2.0
    tau[19:, 2, 5:] = 50.0
    out = run.process(tau / np.float32(k), g.C_EXT_PAPER_MM2, 7.0, {"a": (10.0, run.THETA_A)}, corr)
    o = out["conds"]["a"]
    cond = run.Condition(10.0, run.ref_fstop(run.THETA_A), 7.0)
    tt = corr.correct(np.array([0.5, 2.0, 50.0], np.float32), cond).tau_true
    n = 55  # pixels per row with liquid
    expect_supp = n * (tt[0] + tt[1] + 50.0)
    assert o["sum_tau_true_supp"][-1] == pytest.approx(expect_supp, rel=1e-5)
    assert o["n_flag_spray"][-1] == n  # only the tau 50 row is invalid
    assert o["n_above_trusted_spray"][-1] == 2 * n  # tau 2 and tau 50 rows are above tau_meas 1
    assert o["sum_tau_true_above_trusted"][-1] == pytest.approx(n * (tt[1] + tt[2]), rel=1e-5)


def _roi():
    t = np.array([-0.02, -0.01, 0.0, 0.01, 0.02, 0.78, 0.79, 0.80])
    r = np.array([0.05, -0.3, 0.0, 10.0, 13.0, 13.0, 0.0, 0.0])
    return t, r


def test_roi_cumulative_clips_negative_values():
    t, r = _roi()
    c = g.roi_cumulative_mg(t, r)
    assert c[0] == 0 and np.all(np.diff(c) >= 0)
    rc = np.clip(r, 0, None)
    assert c[-1] == pytest.approx(np.trapezoid(rc, t))
    assert c[1] == pytest.approx(0.5 * 0.05 * 0.01)


def test_injected_mass_roi_total_scale_and_shift():
    t, r = _roi()
    tot = g.roi_cumulative_mg(t, r)[-1]
    tq = np.array([-1.0, 0.01, 0.5, 5.0])
    m = g.injected_mass_roi_mg(tq, t, r)
    assert m[0] == 0 and m[-1] == pytest.approx(tot)
    m10 = g.injected_mass_roi_mg(tq, t, r, m_tot=10.0)
    np.testing.assert_allclose(m10, m * 10.0 / tot)
    # shift: ROI time 0 placed at t_soi
    assert g.injected_mass_roi_mg(0.51, t, r, t_soi_ms=0.01) == pytest.approx(g.injected_mass_roi_mg(0.5, t, r))


def test_ecn_roi_file_total():
    from training.g3_mass.run import ECN_ROI_CSV, m_inj_mg

    t, r = g.load_ecn_roi(ECN_ROI_CSV)
    assert t[0] == pytest.approx(-0.073) and t[-1] == pytest.approx(1.127) and len(t) == 121
    assert np.trapezoid(r, t) == pytest.approx(10.16, abs=0.005)
    assert m_inj_mg(np.array([5.0]), "ecn_roi")[0] == pytest.approx(10.165, abs=0.002)
    assert m_inj_mg(np.array([5.0]), "ecn_roi_10mg")[0] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        m_inj_mg(np.array([0.1]), "bogus")


def test_apparent_roi_of_linear_mass():
    from training.g3_mass.run import apparent_roi

    t = g.cell_times_ms(100)
    q = apparent_roi(t, 12.0 * np.clip(t, 0, None))
    assert np.isnan(q[:2]).all() and np.isnan(q[-2:]).all()
    np.testing.assert_allclose(q[30:90], 12.0, rtol=1e-9)
