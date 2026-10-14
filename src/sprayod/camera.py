"""Camera -> equivalent F-stop conversion."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraResult:
    theta_c_deg: float
    n_eq: float
    working_distance_mm: float


def equivalent_fstop(
    focal_mm: float,
    f_number: float,
    working_distance_mm: float | None = None,
    magnification: float | None = None,
    z_sim_mm: float = 1230.0,
    f_sim_mm: float = 135.0,
) -> CameraResult:
    """Map a real camera to the simulated reference camera's F-stop.

    Half collection angle: tan(theta_c) = f / (2 N z).
    Equivalent F-stop:     N_eq = f_sim / (2 z_sim tan(theta_c)).
    Exactly one of working_distance_mm / magnification must be given
    (thin lens: z = f (1 + m) / m).
    """
    if (working_distance_mm is None) == (magnification is None):
        raise ValueError("give exactly one of working_distance_mm or magnification")
    if not (focal_mm > 0 and f_number > 0):
        raise ValueError("focal_mm and f_number must be positive")
    if working_distance_mm is None:
        if not magnification > 0:
            raise ValueError("magnification must be positive")
        working_distance_mm = focal_mm * (1.0 + magnification) / magnification
    if not working_distance_mm > 0:
        raise ValueError("working_distance_mm must be positive")

    tan_c = focal_mm / (2.0 * f_number * working_distance_mm)
    n_eq = f_sim_mm / (2.0 * z_sim_mm * tan_c)
    return CameraResult(math.degrees(math.atan(tan_c)), n_eq, float(working_distance_mm))
