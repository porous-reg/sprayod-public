"""Runtime lookup table: multilinear over (half-angle, N_eq, log d); numpy only."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .domain import Condition


def _bracket(axis: np.ndarray, v: float) -> tuple[int, float]:
    """Lower node index and upper-node weight (0..1) for v on a sorted axis."""
    i = int(np.searchsorted(axis, v, side="right")) - 1
    i = min(max(i, 0), axis.size - 2)
    w = (v - axis[i]) / (axis[i + 1] - axis[i])
    return i, float(min(max(w, 0.0), 1.0))


class Lut:
    def __init__(self, half_angle_deg, n_eq, diameter_um, tau_meas, true_od):
        self.half_angle_deg = np.asarray(half_angle_deg, dtype=np.float64)
        self.n_eq = np.asarray(n_eq, dtype=np.float64)
        self.diameter_um = np.asarray(diameter_um, dtype=np.float64)
        self._log_d = np.log(self.diameter_um)
        self.tau_meas = np.asarray(tau_meas, dtype=np.float64)
        self.true_od = np.asarray(true_od)
        expected = (self.half_angle_deg.size, self.n_eq.size, self.diameter_um.size, self.tau_meas.size)
        if self.true_od.shape != expected:
            raise ValueError(f"true_od shape {self.true_od.shape} does not match axes {expected}")

    @classmethod
    def load(cls, path, key: str = "true_od") -> "Lut":
        """Load a table; key "resid_od" (A1 card) fills the same ``true_od`` slot."""
        with np.load(path) as z:
            return cls(z["half_angle_deg"], z["n_eq"], z["diameter_um"], z["tau_meas"], z[key])

    def curve(self, cond: Condition) -> tuple[np.ndarray, np.ndarray]:
        i, wa = _bracket(self.half_angle_deg, cond.half_angle_deg)
        j, wn = _bracket(self.n_eq, cond.n_eq)
        k, wd = _bracket(self._log_d, math.log(cond.diameter_um))
        out = np.zeros(self.tau_meas.size, dtype=np.float64)
        for a, fa in ((0, 1 - wa), (1, wa)):
            for b, fb in ((0, 1 - wn), (1, wn)):
                for c, fc in ((0, 1 - wd), (1, wd)):
                    w = fa * fb * fc
                    if w:
                        out += w * self.true_od[i + a, j + b, k + c]
        return self.tau_meas, out
