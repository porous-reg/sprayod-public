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
