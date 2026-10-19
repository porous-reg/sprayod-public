"""Task 1 (V4): Mie scattering pdf for the Nunes et al. (2026) model."""
import numpy as np
from scipy.integrate import trapezoid

from training.nunes.mie_phase import q_sca_ext, scattering_pdf

M_OURS = 1.395 / 1.000298
LAMBDA_UM = 0.525


def _x(d_um):
    return 2 * np.pi * 1.000298 * (d_um / 2) / LAMBDA_UM


def _mass_below(gamma, pdf, upper_deg):
    sel = gamma <= np.radians(upper_deg)
    return 2 * np.pi * trapezoid((pdf * np.sin(gamma))[sel], gamma[sel])


def test_pdf_normalised_and_resolved():
    for x in (15.0, 50.0, 129.0):
        gamma, pdf = scattering_pdf(M_OURS, x)
        assert gamma[0] == 0.0 and np.isclose(gamma[-1], np.pi)
        assert np.all(np.diff(gamma) > 0)
        # normalisation uses x^2 Q_sca (Eq. 5), so this checks the grid resolution
        assert abs(_mass_below(gamma, pdf, 180.0) - 1.0) < 1e-4
        g2, p2 = scattering_pdf(M_OURS, x, n_gamma=40001)
        a, b = _mass_below(gamma, pdf, 3.0), _mass_below(g2, p2, 3.0)
        assert abs(a / b - 1.0) < 0.005


def test_qext_matches_sprayod_mie():
    from sprayod.mie import q_ext
    _, qext = q_sca_ext(M_OURS, _x(7.0))
    assert abs(qext - q_ext(7.0)) < 1e-6


def test_qsca_equals_qext_without_absorption():
    qsca, qext = q_sca_ext(M_OURS, 50.0)
    assert abs(qsca - qext) < 1e-9


def test_forward_peak_width():
    gamma, pdf = scattering_pdf(M_OURS, 129.0)
    half = pdf[0] / 2
    hwhm = np.degrees(gamma[np.argmax(pdf < half)])
    assert 0.3 < hwhm < 1.5


def test_guard_rejects_wrong_amplitude_normalisation(monkeypatch):
    import miepython
    import pytest

    real = miepython.S1_S2

    def scaled(m, x, mu, norm="albedo", n_pole=0):  # e.g. a changed 'wiscombe' meaning
        s1, s2 = real(m, x, mu, norm=norm, n_pole=n_pole)
        return 2.0 * s1, 2.0 * s2

    monkeypatch.setattr(miepython, "S1_S2", scaled)
    with pytest.raises(RuntimeError, match=miepython.__version__):
        scattering_pdf(M_OURS, 50.0)


def test_guard_rejects_unresolved_grid():
    import pytest
    with pytest.raises(RuntimeError, match="integrates to"):
        scattering_pdf(M_OURS, 129.0, n_gamma=201)
