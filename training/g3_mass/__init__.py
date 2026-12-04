"""G3 mass-closure test: helpers (unit conversion, mass, injected mass, SOI, time axis).

Design: docs/superpowers/specs/2026-11-12-g3-mass-closure-design.md. Run: python -m training.g3_mass.run
Setup facts: docs/refs/hwang2020_setup.md (Hwang et al., Fuel 280 (2020) 118359).
"""
from __future__ import annotations

import math

import numpy as np

PIXEL_MM = 0.191  # Table 2 (p.6)
PIXEL_AREA_MM2 = PIXEL_MM**2
FPS = 67200.0  # Table 2 (p.6), shot1.cih
T0_CELL = 18  # G3/primary/liquid_2e-4.mat column 1: cell 18 is t = 0 ms
D_PAPER_UM = 7.0
C_EXT_PAPER_MM2 = 72.70e-6  # p.6 §2.3.1, d = 7 um
WAVELENGTH_NM = 527.0
N_FUEL = 1.391
N_MEDIUM = 1.0
M_INJ_MG = 10.0  # p.8 §2.5 (ECN standard, not measured per condition)
DUR_HYD_US = 780.0  # hydraulic duration (680 us command)
RAMP_US = 100.0  # trapezoid sensitivity
RHO_PRIMARY = 0.690  # mg/mm3, iso-octane ~20 C (approximate)
RHO_HOT = 0.630  # mg/mm3, iso-octane ~90 C (approximate, not from a checked source)
RHO_PAPER_15C = 0.6987  # mg/mm3, Hwang Table 1 (p.4), 15 C
T_RATIO_MIN_MS = 0.1  # the ratio m_liq/m_inj is evaluated only at t >= this


def droplet_volume_mm3(d_um: float) -> float:
    d = d_um * 1e-3
    return math.pi * d**3 / 6.0


def c_ext_mie_mm2(d_um: float, wavelength_nm: float = WAVELENGTH_NM, n_particle: float = N_FUEL,
                  n_medium: float = N_MEDIUM) -> float:
    """Full Mie extinction cross-section Q_ext * pi d^2 / 4 [mm^2] (sprayod.mie)."""
    from sprayod.mie import q_ext

    d = d_um * 1e-3
    return q_ext(d_um, wavelength_nm, n_particle, n_medium) * math.pi * d**2 / 4.0


def tau_from_plv(plv, c_ext_mm2: float, d_um: float):
    """Eq. 2 inverted: tau = PLV * C_ext / (pi d^3 / 6); PLV in mm (mm3/mm2)."""
    return np.asarray(plv) * (c_ext_mm2 / droplet_volume_mm3(d_um))


def plv_from_tau(tau, c_ext_mm2: float, d_um: float):
    """Eq. 2: PLV = (pi d^3 / 6) * tau / C_ext [mm]."""
    return np.asarray(tau) * (droplet_volume_mm3(d_um) / c_ext_mm2)


def mass_mg(plv_sum_mm, rho_mg_mm3: float = RHO_PRIMARY):
    """m = rho * sum(PLV) * pixel area; plv_sum in mm (sum over pixels of mm3/mm2)."""
    return rho_mg_mm3 * np.asarray(plv_sum_mm, dtype=float) * PIXEL_AREA_MM2


def cell_times_ms(n: int, t0_cell: float = T0_CELL, fps: float = FPS) -> np.ndarray:
    return (np.arange(n) - t0_cell) / fps * 1e3


def injected_mass_mg(t_ms, shape: str = "linear", m_tot: float = M_INJ_MG, dur_us: float = DUR_HYD_US,
                     ramp_us: float = RAMP_US, t_soi_ms: float = 0.0) -> np.ndarray:
    """Cumulative injected mass: 0 before SOI, m_tot after SOI + dur.

    linear: constant rate over dur. trapezoid: linear rise over ramp, plateau, linear fall over ramp
    (total duration dur, same total mass).
    """
    t = (np.asarray(t_ms, dtype=float) - t_soi_ms) * 1e3  # us after SOI
    if shape == "linear":
        return m_tot * np.clip(t / dur_us, 0.0, 1.0)
    if shape != "trapezoid":
        raise ValueError(f"unknown shape {shape!r}")
    if not 0 < 2 * ramp_us <= dur_us:
        raise ValueError("need 0 < 2*ramp <= dur")
    r = m_tot / (dur_us - ramp_us)  # peak rate: area = r * (dur - ramp)
    tc = np.clip(t, 0.0, dur_us)
    rise = np.minimum(tc, ramp_us)
    m = r * rise**2 / (2 * ramp_us)
    m = m + r * np.clip(tc - ramp_us, 0.0, dur_us - 2 * ramp_us)
    fall = np.clip(tc - (dur_us - ramp_us), 0.0, ramp_us)
    m = m + r * (fall - fall**2 / (2 * ramp_us))
    return m


def load_ecn_roi(path) -> tuple[np.ndarray, np.ndarray]:
    """ECN Spray G ROI csv (columns 'time [ms]', 'ROI [mg/ms]') -> (t_ms, roi_mg_per_ms), raw values."""
    import pandas as pd

    d = pd.read_csv(path)
    d.columns = [c.strip() for c in d.columns]
    t = d["time [ms]"].to_numpy(dtype=float)
    r = d["ROI [mg/ms]"].to_numpy(dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(r).all():
        raise ValueError("ROI file: need increasing time and finite ROI")
    return t, r


def roi_cumulative_mg(t_roi, roi) -> np.ndarray:
    """Cumulative trapezoid integral [mg] of the ROI with negative values clipped to 0 (starts at 0)."""
    t, r = np.asarray(t_roi, dtype=float), np.clip(np.asarray(roi, dtype=float), 0.0, None)
    return np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])


def injected_mass_roi_mg(t_ms, t_roi, roi, m_tot: float | None = None, t_soi_ms: float = 0.0) -> np.ndarray:
    """Cumulative injected mass from a measured ROI; ROI time 0 is placed at t_soi_ms (same as the ramps).

    m_tot None: total as measured. Otherwise the shape is scaled to m_tot. 0 before the first ROI sample,
    the total after the last one.
    """
    c = roi_cumulative_mg(t_roi, roi)
    if m_tot is not None:
        c = c * (m_tot / c[-1])
    t = np.asarray(t_ms, dtype=float) - t_soi_ms
    return np.interp(t, np.asarray(t_roi, dtype=float), c, left=0.0, right=c[-1])


def soi_cell(totals, base: slice = slice(1, 16), k_sigma: float = 5.0) -> int:
    """First cell after the base window whose total exceeds median(base) + k * 1.4826 * MAD(base)."""
    x = np.asarray(totals, dtype=float)
    b = x[base]
    med = float(np.median(b))
    sig = 1.4826 * float(np.median(np.abs(b - med)))
    above = np.nonzero(x[base.stop:] > med + k_sigma * max(sig, 1e-12))[0]
    if above.size == 0:
        raise ValueError("no cell rises above the noise")
    return int(base.stop + above[0])


def half_angle_deg_from_full_mrad(full_mrad: float) -> float:
    return math.degrees(full_mrad * 1e-3 / 2.0)


def peak_ratio(t_ms, m_liq, m_inj, t_min_ms: float = T_RATIO_MIN_MS) -> tuple[float, float]:
    """(max of m_liq / m_inj over t >= t_min, time of the max)."""
    t, ml, mi = (np.asarray(v, dtype=float) for v in (t_ms, m_liq, m_inj))
    sel = (t >= t_min_ms) & (mi > 0)
    r = ml[sel] / mi[sel]
    i = int(np.argmax(r))
    return float(r[i]), float(t[sel][i])
