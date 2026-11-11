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
