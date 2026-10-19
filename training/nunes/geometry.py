"""Collected fractions g and h, Nunes et al. (2026) Eq. 13-19.

All angles in radians. omega_c = collection half-angle, omega_d = diffuser
half-angle. Natural-log optical depth; ratio = tau_meas/tau_true (Eq. 10).

Method. Eq. 19 is h = int_D pdf_in(n') F(n') dOmega' with
    F(n') = int_C pdf_sca(gamma(n, n')) dOmega,
the fraction of light scattered from incident direction n' into the
collection cone C. Because C is a cone about +z, F depends only on the polar
angle theta' of n'. Grouping the points of the sphere by their angle gamma
from n' gives an exact 1-D form
    F(theta') = 2*pi * int_0^pi pdf_sca(gamma) sin(gamma) A(gamma, theta') dgamma,
where A is the fraction of the circle at angular distance gamma from n' that
lies inside C (spherical law of cosines):
    A = arccos(clip((cos wc - cos theta' cos gamma) / (sin theta' sin gamma))) / pi.
A is bounded and continuous, so F is integrated with the trapezoid rule on the
pdf's own (fine) gamma grid; the sharp forward lobe is never interpolated.
For theta' = 0 this is the collimated formula h = 2*pi int_0^wc pdf sin dgamma.

Cone (Eq. 17): h = int_0^wd sin(theta') F(theta') dtheta' / (1 - cos wd),
Gauss-Legendre in theta' on sub-intervals split at wc*2^k.

Pyramid (Multi-Scattering source, paper p. 12: "uniform across tilt angle with
respect to the xz and yz cartesian planes"): tilt angles (ax, ay) uniform on
[-wd, wd]^2, direction ~ (tan ax, tan ay, 1). The pdf is uniform in the tilt
angles themselves (no solid-angle Jacobian), so
    g = |{(ax, ay): theta'(ax, ay) <= wc}| / (4 wd^2),
    h = mean over the tilt square of F(theta'(ax, ay)).
This is our reading of one sentence; the paper's explicit pyramidal formula is
in its Supplement 1, which we do not have.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad, trapezoid

DEFAULT_N = 24          # Gauss-Legendre nodes per sub-interval
APERTURE_MM = 135.0     # lens aperture D = 135 mm / F
DISTANCE_MM = 1230.0    # working distance L


def omega_c_from_fstop(f_number: float) -> float:
    """Collection half-angle atan(D / 2L), D = 135 mm / F (inferred, REFS_SUMMARY 1.4)."""
    return float(np.arctan(APERTURE_MM / f_number / (2.0 * DISTANCE_MM)))


def ratio(g: float, h: float, omega_sca: float = 1.0) -> float:
    """tau_meas / tau_true = 1 - h*omega_sca/g (Eq. 10)."""
    return 1.0 - h * omega_sca / g


# ---------------------------------------------------------------- kernel F(theta')
def collected_from_direction(gamma: np.ndarray, pdf: np.ndarray, omega_c: float,
                             theta_in: np.ndarray) -> np.ndarray:
    """F(theta'): fraction of light scattered from polar angle theta' into C."""
    theta_in = np.atleast_1d(np.asarray(theta_in, float))
    # A = 0 beyond gamma = theta' + wc: trim the gamma grid (keeps one extra point)
    k = min(len(gamma), int(np.searchsorted(gamma, theta_in.max() + omega_c)) + 2)
    gm, pm = gamma[:k], pdf[:k]
    cg, sg = np.cos(gm), np.sin(gm)
    out = np.empty(theta_in.shape)
    for i0 in range(0, theta_in.size, 64):          # chunk to bound memory
        t = theta_in[i0:i0 + 64, None]
        num = np.cos(omega_c) - np.cos(t) * cg
        den = np.sin(t) * sg
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(den > 0.0,
                         np.arccos(np.clip(num / np.where(den > 0, den, 1.0), -1.0, 1.0)) / np.pi,
                         (num <= 0.0).astype(float))
        out[i0:i0 + 64] = 2.0 * np.pi * trapezoid(pm * sg * a, gm, axis=1)
    return out


def _breakpoints(omega_c: float, upper: float) -> np.ndarray:
    """0, wc, 2wc, 4wc, ... (< upper), upper."""
    pts = [0.0]
    b = omega_c
    while b < upper:
        pts.append(b)
        b *= 2.0
    pts.append(upper)
    return np.array(pts)


def _gauss_legendre(edges: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.legendre.leggauss(n)
    a, b = edges[:-1, None], edges[1:, None]
    return ((b - a) / 2 * xs + (a + b) / 2).ravel(), ((b - a) / 2 * ws).ravel()


# ---------------------------------------------------------------- cone (Eq. 17-19)
def g_cone(omega_c: float, omega_d: float) -> float:
    """Eq. 18: (1 - cos wc)/(1 - cos wd) if wc < wd else 1 (collimated: 1)."""
    if omega_d <= 0.0 or omega_c >= omega_d:
        return 1.0
    return float((1.0 - np.cos(omega_c)) / (1.0 - np.cos(omega_d)))


def h_cone(gamma: np.ndarray, pdf: np.ndarray, omega_c: float, omega_d: float,
           n: int = DEFAULT_N) -> float:
    """Eq. 19 for a conical diffuser (Eq. 17); collimated branch when omega_d == 0."""
    if omega_d <= 0.0:
        return float(collected_from_direction(gamma, pdf, omega_c, 0.0)[0])
    t, w = _gauss_legendre(_breakpoints(omega_c, omega_d), n)
    f = collected_from_direction(gamma, pdf, omega_c, t)
    return float(np.sum(w * np.sin(t) * f) / (1.0 - np.cos(omega_d)))


# ---------------------------------------------------------------- pyramid
def _theta_of_tilt(ax, ay):
    return np.arctan(np.hypot(np.tan(ax), np.tan(ay)))


def g_pyramid(omega_c: float, omega_d: float) -> float:
    """Fraction of the tilt square [-wd, wd]^2 whose direction lies inside C."""
    if omega_d <= 0.0:
        return 1.0
    tc = np.tan(omega_c)
    upper = min(omega_c, omega_d)

    def ay_max(ax):  # half-width in ay of the region at fixed ax (one quadrant)
        r = tc**2 - np.tan(ax) ** 2
        return min(omega_d, np.arctan(np.sqrt(max(r, 0.0))))

    kink = np.arctan(np.sqrt(max(tc**2 - np.tan(omega_d) ** 2, 0.0)))  # ay_max hits wd
    pts = [kink] if 0.0 < kink < upper else None
    val, _ = quad(ay_max, 0.0, upper, points=pts, epsabs=1e-14, epsrel=1e-12, limit=200)
    return float(min(val / omega_d**2, 1.0))


def h_pyramid(gamma: np.ndarray, pdf: np.ndarray, omega_c: float, omega_d: float,
              n: int = DEFAULT_N, n_table: int = 1500) -> float:
    """h for the pyramidal (uniform tilt-angle) source.

    Tensor Gauss-Legendre on one quadrant of the tilt square, split at
    wc*2^k in each axis; F(theta') is tabulated on a theta' grid (uniform plus
    a dense block on [0, 4 wc]) and linearly interpolated.
    """
    if omega_d <= 0.0:
        return float(collected_from_direction(gamma, pdf, omega_c, 0.0)[0])
    a, w = _gauss_legendre(_breakpoints(omega_c, omega_d), n)
    th = _theta_of_tilt(a[:, None], a[None, :])
    t_max = float(_theta_of_tilt(omega_d, omega_d))
    table = np.unique(np.concatenate([np.linspace(0.0, t_max, n_table),
                                      np.linspace(0.0, min(4 * omega_c, t_max), n_table // 5)]))
    f = np.interp(th, table, collected_from_direction(gamma, pdf, omega_c, table))
    return float(np.sum(w[:, None] * w[None, :] * f) / omega_d**2)
