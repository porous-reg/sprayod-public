"""Mie efficiencies for homogeneous spheres (via miepython)."""
from __future__ import annotations

import math

import miepython


def _mie(diameter_um: float, wavelength_nm: float, n_particle: float, n_medium: float):
    m = n_particle / n_medium                      # relative index
    lam_um = wavelength_nm * 1e-3 / n_medium       # wavelength in the medium
    x = math.pi * diameter_um / lam_um
    return miepython.single_sphere(m, x, 0)        # (qext, qsca, qback, g)


def q_ext(diameter_um: float, wavelength_nm: float = 525.0,
          n_particle: float = 1.395, n_medium: float = 1.000298) -> float:
    """Extinction efficiency Q_ext."""
    return float(_mie(diameter_um, wavelength_nm, n_particle, n_medium)[0])


def asymmetry_g(diameter_um: float, wavelength_nm: float = 525.0,
                n_particle: float = 1.395, n_medium: float = 1.000298) -> float:
    """Scattering asymmetry parameter g = <cos theta>."""
    return float(_mie(diameter_um, wavelength_nm, n_particle, n_medium)[3])
