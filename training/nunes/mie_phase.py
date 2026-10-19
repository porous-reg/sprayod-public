"""Mie scattering pdf, Nunes et al. (2026) Eq. 4-6 and 14.

Conventions (paper p. 4): x = 2*pi*m2*a/lambda with a = particle RADIUS and
m2 = medium index; relative index m = m1/m2.

Version note: written against miepython 3.0.2. It uses
``miepython.S1_S2(m, x, mu, norm="wiscombe")`` (raw Bohren & Huffman amplitudes,
so 4/x^2 Re S(0) = Q_ext) and ``miepython.efficiencies_mx(m, x)``. The
signatures of the high-level helpers changed in miepython 3.3; re-check the
``norm`` keyword and the return order if miepython is upgraded.
"""
from __future__ import annotations

import miepython
import numpy as np

# breakpoints of the piecewise-uniform gamma grid (deg) and point share per piece
_EDGES_DEG = (0.0, 10.0, 45.0, 180.0)
_SHARE = (0.5, 0.25, 0.25)


def q_sca_ext(m: complex, x: float) -> tuple[float, float]:
    """(Q_sca, Q_ext) for relative index m and size parameter x."""
    qext, qsca, _qback, _g = miepython.efficiencies_mx(m, x)
    return float(qsca), float(qext)


def _gamma_grid(n_gamma: int, gamma_max_deg: float) -> np.ndarray:
    edges = [e for e in _EDGES_DEG if e < gamma_max_deg] + [gamma_max_deg]
    shares = np.array(_SHARE[: len(edges) - 1], float)
    counts = np.maximum(np.round(shares / shares.sum() * (n_gamma - 1)).astype(int), 2)
    pieces = [np.linspace(a, b, c + 1)[:-1] for a, b, c in zip(edges[:-1], edges[1:], counts)]
    return np.radians(np.concatenate(pieces + [[gamma_max_deg]]))


def scattering_pdf(m: complex, x: float, n_gamma: int = 20001,
                   gamma_max_deg: float = 180.0) -> tuple[np.ndarray, np.ndarray]:
    """Scattering-angle pdf per unit solid angle, Eq. 14.

    Returns (gamma [rad], pdf_sca). The grid is piecewise uniform and dense near
    the forward lobe: half of the points lie in 0-10 deg (step 0.001 deg at the
    default n_gamma), a quarter in 10-45 deg, a quarter in 45-180 deg.

    The normalisation integral 2*pi*int Phi sin(gamma) dgamma is taken from
    Eq. 5 (= 2*pi*x^2*Q_sca), so it does not depend on the grid; integrating the
    returned pdf on the grid therefore checks the grid resolution.
    """
    gamma = _gamma_grid(n_gamma, gamma_max_deg)
    s1, s2 = miepython.S1_S2(m, x, np.cos(gamma), norm="wiscombe")
    phi = np.abs(s1) ** 2 + np.abs(s2) ** 2                      # Eq. 4
    qsca, _ = q_sca_ext(m, x)
    pdf = phi / (2.0 * np.pi * x**2 * qsca)                       # Eq. 14 with Eq. 5
    return gamma, pdf
