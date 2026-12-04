"""Camera -> collection half-angle theta_c, and theta_c <-> reference F-stop.

The user-facing camera parameter is the collection half-angle theta_c [deg].
The LUT keeps its F axis of the simulated reference camera
(f_sim = 135 mm, z_sim = 1230 mm), so every theta_c is converted to that
reference F-stop before the domain check and the interpolation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

F_SIM_MM = 135.0
Z_SIM_MM = 1230.0


def ref_fstop(theta_c_deg: float) -> float:
    """Reference-camera F-stop with the same collection half-angle."""
    return F_SIM_MM / (2.0 * Z_SIM_MM * math.tan(math.radians(theta_c_deg)))


def angle_from_ref_fstop(n: float) -> float:
    """Collection half-angle [deg] of the reference camera at F-stop n."""
    return math.degrees(math.atan(F_SIM_MM / (2.0 * Z_SIM_MM * n)))


@dataclass(frozen=True)
class CameraResult:
    theta_c_deg: float
    n_eq: float  # internal reference F-stop; LUT axis only
    working_distance_mm: float | None
    camera_input: str = "lens"

    def metadata(self) -> dict:
        return {
            "collection_half_angle_deg": self.theta_c_deg,
            "camera_input": self.camera_input,
            "internal_ref_fstop": self.n_eq,
            "working_distance_mm": self.working_distance_mm,
        }


def collection_angle(
    focal_mm: float,
    f_number: float,
    working_distance_mm: float | None = None,
    magnification: float | None = None,
) -> CameraResult:
    """Collection half-angle of a real camera: tan(theta_c) = f / (2 N z).

    Exactly one of working_distance_mm / magnification must be given
    (thin lens: z = f (1 + m) / m). Reference F-stop:
    n_eq = f_sim / (2 z_sim tan(theta_c)).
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
    n_eq = F_SIM_MM / (2.0 * Z_SIM_MM * tan_c)
    return CameraResult(math.degrees(math.atan(tan_c)), n_eq, float(working_distance_mm), "lens")


def from_collection_angle(theta_c_deg: float) -> CameraResult:
    """Camera given directly by its collection half-angle theta_c [deg]."""
    theta = float(theta_c_deg)
    if not (math.isfinite(theta) and 0.0 < theta < 90.0):
        raise ValueError("collection angle must be between 0 and 90 degrees (exclusive)")
    return CameraResult(theta, ref_fstop(theta), None, "angle")


def equivalent_fstop(
    focal_mm: float,
    f_number: float,
    working_distance_mm: float | None = None,
    magnification: float | None = None,
    z_sim_mm: float = Z_SIM_MM,
    f_sim_mm: float = F_SIM_MM,
) -> CameraResult:
    """Compatibility alias of collection_angle (old name and signature)."""
    cam = collection_angle(focal_mm, f_number, working_distance_mm, magnification)
    if (z_sim_mm, f_sim_mm) == (Z_SIM_MM, F_SIM_MM):
        return cam
    tan_c = focal_mm / (2.0 * f_number * cam.working_distance_mm)
    return replace(cam, n_eq=f_sim_mm / (2.0 * z_sim_mm * tan_c))
