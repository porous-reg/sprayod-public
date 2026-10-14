"""Projected liquid volume per area (PLVF) <-> optical depth."""
from __future__ import annotations

from typing import Literal

import numpy as np

_TO_UM = {"mm": 1000.0, "um": 1.0}


def _plvf_um(unit: str) -> float:
    if unit not in _TO_UM:
        raise ValueError(f"unit must be 'mm' or 'um', got {unit!r}")
    return _TO_UM[unit]


def tau_from_plvf(plvf, diameter_um: float, q_ext: float, unit: Literal["mm", "um"]) -> np.ndarray:
    """tau = (3 Q_ext / (2 d)) * PLVF (float32). PLVF is in ``unit``; d is always in um."""
    k = 3.0 * q_ext / (2.0 * diameter_um) * _plvf_um(unit)
    return np.asarray(plvf, dtype=np.float32) * np.float32(k)


def plvf_from_tau(tau, diameter_um: float, q_ext: float, unit: Literal["mm", "um"]) -> np.ndarray:
    """Inverse of tau_from_plvf; result (float32) is in ``unit``."""
    k = 2.0 * diameter_um / (3.0 * q_ext) / _plvf_um(unit)
    return np.asarray(tau, dtype=np.float32) * np.float32(k)
