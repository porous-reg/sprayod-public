"""Mie efficiencies for homogeneous spheres (via miepython)."""
from __future__ import annotations

import miepython


def _mie(diameter_um: float, wavelength_nm: float, n_particle: float, n_medium: float):
    # public API, stable across miepython 3.x (single_sphere changed its signature in 3.3)
    # efficiencies() uses the vacuum wavelength and the absolute index of the sphere
    return miepython.efficiencies(n_particle, diameter_um, wavelength_nm * 1e-3,
                                  n_env=n_medium)  # (qext, qsca, qback, g)


def q_ext(diameter_um: float, wavelength_nm: float = 525.0,
          n_particle: float = 1.395, n_medium: float = 1.000298) -> float:
    """Extinction efficiency Q_ext."""
    return float(_mie(diameter_um, wavelength_nm, n_particle, n_medium)[0])


def asymmetry_g(diameter_um: float, wavelength_nm: float = 525.0,
                n_particle: float = 1.395, n_medium: float = 1.000298) -> float:
    """Scattering asymmetry parameter g = <cos theta>."""
    return float(_mie(diameter_um, wavelength_nm, n_particle, n_medium)[3])
