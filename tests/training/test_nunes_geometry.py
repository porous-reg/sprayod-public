"""Task 2 (V4): collected fractions g and h (Nunes et al. 2026, Eq. 13-19)."""
import numpy as np
import pytest

from training.nunes.geometry import (g_cone, g_pyramid, h_cone, h_pyramid,
                                     omega_c_from_fstop, ratio)
from training.nunes.mie_phase import scattering_pdf

M_PAPER = 1.59 / 1.335
WC_PAPER = np.radians(4.15)
M_OURS = 1.395 / 1.000298


@pytest.fixture(scope="module")
def paper_pdf():
    return scattering_pdf(M_PAPER, 50.0)


@pytest.fixture(scope="module")
def big_drop_pdf():
    x = 2 * np.pi * 1.000298 * (21.5 / 2) / 0.525
    return scattering_pdf(M_OURS, x)


def test_paper_collimated_example(paper_pdf):  # p. 9
    gamma, pdf = paper_pdf
    g = g_cone(WC_PAPER, 0.0)
    h = h_cone(gamma, pdf, WC_PAPER, 0.0)
    assert g == 1.0
    assert abs(h - 0.391) < 0.005
    assert abs(ratio(g, h) - 0.609) < 0.005


def test_paper_diffuse_example(paper_pdf):  # p. 9, omega_d = 10 deg cone
    gamma, pdf = paper_pdf
    wd = np.radians(10.0)
    g = g_cone(WC_PAPER, wd)
    h = h_cone(gamma, pdf, WC_PAPER, wd)
    assert abs(g - 0.173) < 0.001
    assert abs(h - 0.0963) < 0.005
    assert abs(ratio(g, h) - 0.442) < 0.005


def test_g_is_one_when_collection_exceeds_diffuser():
    assert g_cone(np.radians(5.0), np.radians(3.0)) == 1.0
    assert g_cone(np.radians(3.0), np.radians(3.0)) == 1.0
    # pyramid: the tilt square fits inside the collection cone
    assert g_pyramid(np.radians(10.0), np.radians(3.0)) == pytest.approx(1.0, abs=1e-12)


def test_cone_tends_to_collimated(paper_pdf):
    gamma, pdf = paper_pdf
    h0 = h_cone(gamma, pdf, WC_PAPER, 0.0)
    h1 = h_cone(gamma, pdf, WC_PAPER, 1e-4)
    assert abs(h1 / h0 - 1.0) < 0.005


@pytest.mark.parametrize("shape", ["cone", "pyramid"])
def test_h_over_g_converged(big_drop_pdf, shape):
    gamma, pdf = big_drop_pdf
    wc, wd = omega_c_from_fstop(8.0), np.radians(30.0)
    gf, hf = (g_cone, h_cone) if shape == "cone" else (g_pyramid, h_pyramid)
    g = gf(wc, wd)
    r1 = hf(gamma, pdf, wc, wd) / g
    r2 = hf(gamma, pdf, wc, wd, n=2 * 24) / g
    assert abs(r2 / r1 - 1.0) < 0.005
    # the pdf grid too (n_gamma x2)
    g2, p2 = scattering_pdf(M_OURS, 2 * np.pi * 1.000298 * 10.75 / 0.525, n_gamma=40001)
    r3 = hf(g2, p2, wc, wd) / g
    assert abs(r3 / r1 - 1.0) < 0.005


def test_pyramid_equals_cone_shape_check():
    wc, wd = np.radians(1.0), np.radians(5.0)
    approx = np.pi * wc**2 / (4 * wd**2)
    assert abs(g_pyramid(wc, wd) / approx - 1.0) < 0.02


def test_pyramid_tends_to_collimated(paper_pdf):
    gamma, pdf = paper_pdf
    h0 = h_cone(gamma, pdf, WC_PAPER, 0.0)
    assert h_pyramid(gamma, pdf, WC_PAPER, 0.0) == pytest.approx(h0)
    assert abs(h_pyramid(gamma, pdf, WC_PAPER, 1e-4) / h0 - 1.0) < 0.005


def test_omega_c_from_fstop():
    assert np.degrees(omega_c_from_fstop(1.0)) == pytest.approx(3.14, abs=0.01)
    assert np.degrees(omega_c_from_fstop(8.0)) == pytest.approx(0.393, abs=0.002)


def test_ratio():
    assert ratio(0.5, 0.25) == pytest.approx(0.5)
    assert ratio(0.5, 0.25, omega_sca=0.5) == pytest.approx(0.75)


def test_pyramid_tan_limits(paper_pdf):
    from training.nunes.geometry import g_pyramid_tan, h_pyramid_tan
    gamma, pdf = paper_pdf
    wc, wd = np.radians(1.0), np.radians(5.0)
    approx = np.pi * np.tan(wc) ** 2 / (4 * np.tan(wd) ** 2)
    assert g_pyramid_tan(wc, wd) == pytest.approx(approx, rel=1e-12)
    assert g_pyramid_tan(np.radians(10.0), np.radians(3.0)) == 1.0
    # partial overlap: exact area vs a fine grid count
    wc2, wd2 = np.radians(6.0), np.radians(5.0)
    u = np.linspace(0, np.tan(wd2), 4001)
    uu, vv = np.meshgrid(u, u)
    assert g_pyramid_tan(wc2, wd2) == pytest.approx(np.mean(uu**2 + vv**2 <= np.tan(wc2) ** 2), abs=2e-3)
    h0 = h_cone(gamma, pdf, WC_PAPER, 0.0)
    assert h_pyramid_tan(gamma, pdf, WC_PAPER, 0.0) == pytest.approx(h0)
    assert abs(h_pyramid_tan(gamma, pdf, WC_PAPER, 1e-4) / h0 - 1.0) < 0.005


def test_shared_table_matches_own_table(big_drop_pdf):
    from training.nunes.geometry import f_table, g_h, pyramid_theta_max
    gamma, pdf = big_drop_pdf
    wc = omega_c_from_fstop(2.0)
    table = f_table(gamma, pdf, wc, pyramid_theta_max(np.radians(30.0)))
    for ill in ("pyramid", "pyramid_tan"):
        for wd_deg in (5.0, 30.0):
            _, h_own = g_h(ill, gamma, pdf, wc, np.radians(wd_deg))
            _, h_shared = g_h(ill, gamma, pdf, wc, np.radians(wd_deg), table=table)
            assert h_shared == pytest.approx(h_own, rel=1e-3)
    with pytest.raises(ValueError):
        g_h("disc", gamma, pdf, wc, 0.1)


def test_kernel_equals_direct_2d_integration(paper_pdf):
    """F(theta') from the arc-fraction form == direct int_C pdf(gamma(n, n')) dOmega."""
    from training.nunes.geometry import collected_from_direction
    gamma, pdf = paper_pdf
    wc = WC_PAPER
    xs, ws = np.polynomial.legendre.leggauss(200)
    phi = np.linspace(0.0, 2 * np.pi, 4001)[:-1]
    for tp_deg in (0.0, 2.0, 4.15, 8.0):
        tp = np.radians(tp_deg)
        edges = sorted({0.0, min(tp, wc), wc})
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            th = (b - a) / 2 * xs + (a + b) / 2
            cg = np.cos(th)[:, None] * np.cos(tp) + np.sin(th)[:, None] * np.sin(tp) * np.cos(phi)[None, :]
            f = np.interp(np.arccos(np.clip(cg, -1, 1)), gamma, pdf)
            total += np.sum((b - a) / 2 * ws * np.sin(th) * f.mean(axis=1)) * 2 * np.pi
        assert collected_from_direction(gamma, pdf, wc, tp)[0] == pytest.approx(total, rel=1e-4)
