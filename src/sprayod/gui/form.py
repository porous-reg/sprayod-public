"""Qt-free GUI form state and validation (must not import PySide6)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sprayod.camera import equivalent_fstop
from sprayod.pipeline import InputError, RunParams

LABELS: dict[str, str] = {
    "input_type": "Input type",
    "input": "Input file",
    "key": "Dataset key",
    "i0": "Reference image I0",
    "i0_key": "I0 dataset key",
    "dark": "Dark image",
    "dark_key": "Dark dataset key",
    "roi": "ROI",
    "saturation": "Saturation level",
    "od_base": "OD logarithm base",
    "plvf_unit": "PLVF unit",
    "half_angle": "Diffuser half-angle (°)",
    "diameter": "Droplet diameter (µm)",
    "focal": "Focal length (mm)",
    "fnumber": "F-number",
    "distance": "Working distance (mm)",
    "magnification": "Magnification",
    "q_ext": "Extinction efficiency Q_ext",
    "wavelength": "Wavelength (nm)",
    "n_particle": "Particle refractive index",
    "out_dir": "Output folder",
    "fmt": "Output format",
}

TOOLTIPS: dict[str, str] = {
    "half_angle": "Half of the full diffuser angle. A 20° diffuser → 10.",
    "diameter": "Representative droplet diameter (Sauter mean).",
    "focal": "Lens focal length.",
    "fnumber": "Lens aperture F-number.",
    "distance": "Distance from the lens to the spray plane.",
    "magnification": "Image magnification; used instead of working distance.",
    "q_ext": "Use 'auto' to compute it from Mie theory, or enter a number.",
}

_NUMERIC = ("half_angle", "diameter", "focal", "fnumber", "distance", "magnification",
            "saturation", "wavelength", "n_particle")


_PATHS = ("input", "i0", "dark", "out_dir")


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def clean_path(v) -> str:
    """Path text without surrounding spaces and double quotes.

    Windows "Copy as path" pastes the path with the quotes around it.
    """
    return "" if v is None else str(v).strip().strip('"').strip()


def _num(label: str, v, problems: list[str]) -> float | None:
    """Parse a number; append a problem and return None if invalid."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        x = float(v)
    else:
        s = str(v).strip()
        if "," in s:
            problems.append(f"{label}: use a decimal point, not a comma ('{s}')")
            return None
        try:
            x = float(s)
        except ValueError:
            problems.append(f"{label}: '{s}' is not a number")
            return None
    if x != x or x in (float("inf"), float("-inf")):
        problems.append(f"{label}: must be a finite number")
        return None
    return x


@dataclass
class FormState:
    input_type: str = "raw"
    input: Path | str | None = None
    half_angle: str | float | None = None
    diameter: str | float | None = None
    focal: str | float | None = None
    fnumber: str | float | None = None
    key: str | None = None
    i0: Path | str | None = None
    i0_key: str | None = None
    dark: Path | str | None = None
    dark_key: str | None = None
    roi: str | None = None
    saturation: str | float | None = None
    od_base: str | None = None
    plvf_unit: str | None = None
    q_ext: str | float = "auto"
    wavelength: str | float = "525"
    n_particle: str | float = "1.395"
    distance: str | float | None = None
    magnification: str | float | None = None
    out_dir: Path | str | None = None
    fmt: str = "npz"
    use_magnification: bool = False

    def required_fields(self) -> list[str]:
        extra = {"raw": ["i0"], "odmap": ["od_base"], "plvf": ["plvf_unit"]}.get(self.input_type, [])
        cam = "magnification" if self.use_magnification else "distance"
        return ["input", *extra, "half_angle", "diameter", "focal", "fnumber", cam]

    def to_params(self) -> RunParams:
        problems: list[str] = []
        if self.input_type not in ("raw", "odmap", "plvf"):
            problems.append(f"{LABELS['input_type']}: must be raw, odmap or plvf")
        for f in self.required_fields():
            v = getattr(self, f)
            if _blank(clean_path(v) if f in _PATHS else v):
                problems.append(f"{LABELS[f]}: required")
        vals: dict[str, float | None] = {}
        for f in _NUMERIC:
            v = getattr(self, f)
            if _blank(v):
                continue
            if f == "distance" and self.use_magnification:
                continue
            if f == "magnification" and not self.use_magnification:
                continue
            x = _num(LABELS[f], v, problems)
            if x is not None and f in ("half_angle", "saturation"):
                if x < 0:
                    problems.append(f"{LABELS[f]}: must not be negative")
                    x = None
            elif x is not None and x <= 0:
                problems.append(f"{LABELS[f]}: must be positive")
                x = None
            vals[f] = x
        q_ext: float | str = "auto"
        if not (isinstance(self.q_ext, str) and self.q_ext.strip().lower() in ("", "auto")):
            q = _num(LABELS["q_ext"], self.q_ext, problems)
            if q is not None and q <= 0:
                problems.append(f"{LABELS['q_ext']}: must be positive")
            elif q is not None:
                q_ext = q
        if not _blank(self.od_base) and self.od_base not in ("e", "10"):
            problems.append(f"{LABELS['od_base']}: must be e or 10")
        if not _blank(self.plvf_unit) and self.plvf_unit not in ("mm", "um"):
            problems.append(f"{LABELS['plvf_unit']}: must be mm or um")
        if problems:
            raise InputError("Fix these fields: " + "; ".join(problems))

        def opt(v):
            return None if _blank(v) else v

        def path(v):
            v = clean_path(v)
            return None if not v else Path(v)

        return RunParams(
            input_type=self.input_type,
            input=Path(clean_path(self.input)),
            half_angle=vals["half_angle"],
            diameter=vals["diameter"],
            focal=vals["focal"],
            fnumber=vals["fnumber"],
            key=opt(self.key),
            i0=path(self.i0),
            i0_key=opt(self.i0_key),
            dark=path(self.dark),
            dark_key=opt(self.dark_key),
            roi=opt(self.roi),
            saturation=vals.get("saturation"),
            od_base=opt(self.od_base),
            plvf_unit=opt(self.plvf_unit),
            q_ext=q_ext,
            wavelength=vals.get("wavelength", 525.0),
            n_particle=vals.get("n_particle", 1.395),
            distance=vals.get("distance"),
            magnification=vals.get("magnification"),
        )


def camera_summary(state: FormState, limits: dict) -> tuple[str, bool]:
    """One-line camera summary and whether N_eq is inside the model domain."""
    cam = "magnification" if state.use_magnification else "distance"
    missing = [LABELS[f] for f in ("focal", "fnumber", cam) if _blank(getattr(state, f))]
    if missing:
        return "Enter " + ", ".join(missing), False
    problems: list[str] = []
    vals = {f: _num(LABELS[f], getattr(state, f), problems) for f in ("focal", "fnumber", cam)}
    if problems:
        return problems[0], False
    try:
        r = equivalent_fstop(
            vals["focal"], vals["fnumber"],
            working_distance_mm=None if state.use_magnification else vals["distance"],
            magnification=vals["magnification"] if state.use_magnification else None,
        )
    except ValueError as e:
        return str(e), False
    s = f"θc = {r.theta_c_deg:.3f}°, N_eq = {r.n_eq:.2f}"
    lo, hi = limits["n_eq"]
    if not (lo <= r.n_eq <= hi):
        return f"{s} (outside {lo:g}–{hi:g})", False
    return s, True
