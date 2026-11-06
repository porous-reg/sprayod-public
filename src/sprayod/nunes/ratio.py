"""Nunes single-scattering ratio R = tau_meas / tau_true for one user condition.

Same numbers as ``training.nunes.compare.nunes_ratios(..., "pyramid_tan")``
(wavelength, indices and the F(theta') table are copied from there). The
n_eq argument plays the role of the F-stop in ``omega_c_from_fstop``.
The F table always spans [0, THETA_MAX] with THETA_MAX set by the largest
supported half-angle (30 deg), as in the 840-condition grid computation.
"""
from __future__ import annotations

import numpy as np

from sprayod.nunes.geometry import f_table, g_h, omega_c_from_fstop, pyramid_theta_max
from sprayod.nunes.mie_phase import scattering_pdf

WAVELENGTH_UM = 0.525
N_PARTICLE = 1.395
N_MEDIUM = 1.000298
HA_MAX_DEG = 30.0
THETA_MAX = pyramid_theta_max(np.radians(HA_MAX_DEG)) + 1e-9

_PDF: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def size_parameter(d_um: float) -> float:
    """x = 2*pi*m2*a/lambda, a = d/2 (paper p. 4)."""
    return 2.0 * np.pi * N_MEDIUM * (d_um / 2.0) / WAVELENGTH_UM


def _pdf(d_um: float):
    key = round(float(d_um), 6)
    if key not in _PDF:
        _PDF[key] = scattering_pdf(N_PARTICLE / N_MEDIUM, size_parameter(key))
    return _PDF[key]


def nunes_ratio(half_angle_deg: float, n_eq: float, diameter_um: float) -> float:
    """R for diffuser half-angle [deg], equivalent F-stop and droplet diameter [um]."""
    gamma, pdf = _pdf(diameter_um)
    wc, wd = omega_c_from_fstop(n_eq), np.radians(half_angle_deg)
    table = f_table(gamma, pdf, wc, THETA_MAX) if wd > 0 else None
    g, h = g_h("pyramid_tan", gamma, pdf, wc, wd, table=table)
    return float(1.0 - h / g)
