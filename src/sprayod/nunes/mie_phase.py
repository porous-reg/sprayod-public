"""Mie scattering pdf, Nunes et al. (2026) Eq. 4-6 and 14.

Conventions (paper p. 4): x = 2*pi*m2*a/lambda with a = particle RADIUS and
m2 = medium index; relative index m = m1/m2.

Version note: pyproject pins miepython>=3,<4 (tested 3.0.2-3.3.0); this
module was run on 3.0.2. It uses ``miepython.S1_S2(m, x, mu, norm="wiscombe")``
(expected: raw Bohren & Huffman amplitudes) and ``miepython.efficiencies_mx``.
The norm semantics are not assumed: ``scattering_pdf`` checks at run time the
optical theorem 4/x^2 Re S1(mu=1) = Q_ext (rel. 1e-6) and the grid
normalisation 2*pi*int pdf sin dgamma = 1 (abs. 1e-3), and raises
RuntimeError naming the miepython version if either fails.
"""
from __future__ import annotations

import miepython
import numpy as np
from scipy.integrate import trapezoid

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
    qsca, qext = q_sca_ext(m, x)
    s1_fwd = s1[0] if gamma[0] == 0.0 else miepython.S1_S2(m, x, np.array([1.0]), norm="wiscombe")[0][0]
    q_theorem = 4.0 / x**2 * float(np.real(s1_fwd))              # Eq. 6
    if not abs(q_theorem - qext) < 1e-6 * qext:
        raise RuntimeError(
            f"miepython {miepython.__version__}: S1_S2(norm='wiscombe') is not the raw "
            f"Bohren-Huffman amplitude (4/x^2 Re S1(0) = {q_theorem:.8g}, Q_ext = {qext:.8g}); "
            "update src/sprayod/nunes/mie_phase.py for this miepython version")
    pdf = phi / (2.0 * np.pi * x**2 * qsca)                       # Eq. 14 with Eq. 5
    if gamma_max_deg >= 180.0:
        total = 2.0 * np.pi * trapezoid(pdf * np.sin(gamma), gamma)
        if not abs(total - 1.0) < 1e-3:
            raise RuntimeError(
                f"miepython {miepython.__version__}: scattering pdf integrates to {total:.6f} "
                f"(m={m}, x={x}, n_gamma={n_gamma}); grid too coarse or norm semantics changed")
    return gamma, pdf
