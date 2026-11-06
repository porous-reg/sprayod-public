"""Validity domain of the model and measured-OD support lookup."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .camera import angle_from_ref_fstop

FLAG_OUT_OF_SUPPORT = 1
FLAG_NAN = 2
FLAG_SATURATED = 4
# Measured OD above the model card's "trusted_tau_meas_max" (set only when the card has that key).
FLAG_ABOVE_TRUSTED = 8

# Tolerance below the lower measured-OD support bound before FLAG_OUT_OF_SUPPORT
# is set. It equals the support widening used to build the table
# (training/lut.py SUPPORT_WIDEN), so the table is fitted down to lo - 0.25.
# Background noise gives small negative OD; it must not count as out of support.
# The upper bound has no tolerance.
SUPPORT_LOWER_TOL = 0.25

_WAVELENGTH_NM = 525.0
_N_PARTICLE = 1.395
_WAVELENGTH_TOL_NM = 5.0
_N_PARTICLE_TOL = 0.02


class DomainError(ValueError):
    pass


def display_range(lo: float, hi: float, digits: int = 3) -> tuple[float, float]:
    """(lo, hi) rounded inward to ``digits`` decimals: every displayed value passes the exact check."""
    s = 10 ** digits
    return math.ceil(lo * s) / s, math.floor(hi * s) / s


@dataclass(frozen=True)
class Condition:
    half_angle_deg: float
    n_eq: float
    diameter_um: float


class Domain:
    def __init__(self, ranges: dict[str, tuple[float, float]], support: list[dict], simulation: dict | None = None):
        self.ranges = ranges
        self.simulation = simulation or {}
        self._ha = ranges["diffuser_half_angle_deg"]
        self._n = ranges["f_stop"]
        self._d = ranges["droplet_diameter_um"]
        pts = np.array(
            [[s["diffuser_half_angle_deg"], s["f_stop"], s["droplet_diameter_um"]] for s in support], dtype=float
        )
        x = self._normalize(pts[:, 0], pts[:, 1], pts[:, 2])
        lo = np.array([s["measured_od_min"] for s in support], dtype=float)
        hi = np.array([s["measured_od_max"] for s in support], dtype=float)
        self._lin = (LinearNDInterpolator(x, lo), LinearNDInterpolator(x, hi))
        self._nn = (NearestNDInterpolator(x, lo), NearestNDInterpolator(x, hi))

    @classmethod
    def from_card(cls, card: dict) -> "Domain":
        ranges = {k: (float(v[0]), float(v[1])) for k, v in card["feature_ranges"].items()}
        return cls(ranges, card["support"], card.get("simulation"))

    def limits(self) -> dict[str, tuple[float, float]]:
        """Validated (min, max) per condition field, keyed like Condition.

        "collection_angle_deg" is the exact theta_c range of the n_eq range
        (a high F-stop is a small angle). Display it with display_range().
        """
        return {"half_angle_deg": self._ha, "n_eq": self._n, "diameter_um": self._d,
                "collection_angle_deg": (angle_from_ref_fstop(self._n[1]), angle_from_ref_fstop(self._n[0]))}

    def _normalize(self, ha, n, d):
        ha, n, d = np.asarray(ha, float), np.asarray(n, float), np.asarray(d, float)
        return np.column_stack(
            [
                (ha - self._ha[0]) / (self._ha[1] - self._ha[0]),
                (n - self._n[0]) / (self._n[1] - self._n[0]),
                (np.log(d) - math.log(self._d[0])) / (math.log(self._d[1]) - math.log(self._d[0])),
            ]
        )

    def check(self, cond: Condition) -> None:
        for label, v, (lo, hi) in (
            ("half_angle_deg", cond.half_angle_deg, self._ha),
            ("n_eq (internal reference F-stop)", cond.n_eq, self._n),
            ("diameter_um", cond.diameter_um, self._d),
        ):
            if not (lo <= v <= hi):  # also rejects NaN
                raise DomainError(f"{label}={v} outside validated range [{lo}, {hi}]")

    def support(self, cond: Condition) -> tuple[float, float]:
        q = self._normalize([cond.half_angle_deg], [cond.n_eq], [cond.diameter_um])
        out = []
        for lin, nn in zip(self._lin, self._nn):
            v = float(lin(q)[0])
            if math.isnan(v):
                v = float(nn(q)[0])
            out.append(v)
        return out[0], out[1]

    def warnings(self, wavelength_nm: float | None, n_particle: float | None) -> list[str]:
        w = []
        if wavelength_nm is not None and abs(wavelength_nm - _WAVELENGTH_NM) > _WAVELENGTH_TOL_NM:
            w.append(
                f"wavelength {wavelength_nm} nm differs from the simulated {_WAVELENGTH_NM:g} nm "
                f"by more than {_WAVELENGTH_TOL_NM:g} nm; correction may be biased"
            )
        if n_particle is not None and abs(n_particle - _N_PARTICLE) > _N_PARTICLE_TOL:
            w.append(
                f"particle refractive index {n_particle} differs from the simulated {_N_PARTICLE} "
                f"by more than {_N_PARTICLE_TOL}; correction may be biased"
            )
        return w
