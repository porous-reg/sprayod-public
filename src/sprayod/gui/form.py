"""Qt-free GUI form state and validation (must not import PySide6)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sprayod.camera import collection_angle, from_collection_angle
from sprayod.domain import display_range
from sprayod.images import GIF_FPS_MAX, ImageOptions
from sprayod.io.frames import FrameRange
from sprayod.pipeline import InputError, RunParams

LABELS: dict[str, str] = {
    "input_type": "Input type",
    "input": "Input file",
    "key": "Dataset key",
    "frames": "Frames (start:stop[:step])",
    "i0": "Reference image I0",
    "i0_key": "I0 dataset key",
    "i0_frames": "I0 frames",
    "dark": "Dark image",
    "dark_key": "Dark dataset key",
    "dark_frames": "Dark frames",
    "roi": "ROI",
    "saturation": "Saturation level",
    "od_base": "OD logarithm base",
    "plvf_unit": "PLVF unit",
    "half_angle": "Diffuser half-angle (°)",
    "diameter": "Droplet diameter (µm)",
    "use_angle": "Enter the collection angle directly",
    "collection_angle": "Collection angle θc (°)",
    "focal": "Focal length (mm)",
    "fnumber": "F-number",
    "distance": "Working distance (mm)",
    "magnification": "Magnification",
    "q_ext": "Extinction efficiency Q_ext",
    "wavelength": "Wavelength (nm)",
    "n_particle": "Particle refractive index",
    "out_dir": "Output folder",
    "fmt": "Output format",
    "images_png": "Frame PNGs",
    "images_gif": "GIF animation",
    "image_scale": "Colour scale",
    "frame_rate": "Frame rate (Hz)",
    "time_offset_ms": "Time of first frame (ms)",
    "gif_fps": "GIF fps",
    "gif_step": "GIF: every Nth frame",
}

SCALE_CHOICES = {"fixed 0–8": "fixed", "auto": "auto"}  # combo text -> ImageOptions.scale

TOOLTIPS: dict[str, str] = {
    "input": "A file (.npy .npz .tif .mat .cine) or a folder of grayscale images (.png .tif .bmp .jpg).",
    "frames": "Input frames to use, e.g. 200:400. 0-based (the first frame is 0); stop is exclusive "
              "(200:400 = frames 200 to 399). Optional step: 0:1000:10. Empty: all frames.",
    "i0_frames": "Frames that make I0 (their mean), e.g. 0:500. With 'Reference image I0' empty, "
                 "they come from the input file (pre-injection frames of the same video). 0-based, stop exclusive.",
    "dark_frames": "Frames that make the dark image (their mean). With 'Dark image' empty, they come from "
                   "the input file. 0-based, stop exclusive.",
    "half_angle": "Half of the full diffuser angle. A 20° diffuser → 10.",
    "diameter": "Representative droplet diameter (Sauter mean).",
    "use_angle": "Enter θc directly instead of computing it from the lens (focal length, F-number, distance).",
    "collection_angle": "Collection half-angle θc = atan(D / (2z)): D = entrance-pupil diameter, z = lens to "
                        "spray distance. Validated range 0.394–3.141°.",
    "focal": "Lens focal length.",
    "fnumber": "Lens aperture F-number.",
    "distance": "Distance from the lens to the spray plane.",
    "magnification": "Image magnification; used instead of working distance.",
    "q_ext": "Use 'auto' to compute it from Mie theory, or enter a number.",
    "images_png": "One PNG per frame (measured | corrected τ) in the folder 'images'. Display only.",
    "images_gif": "An animated GIF of the frames in the folder 'images'. Display only.",
    "image_scale": "fixed: τ 0 to 8 for all frames. auto: 0 to the 99th percentile of corrected τ.",
    "frame_rate": "Camera frame rate, e.g. 67200. Frame labels then show the time in ms. Empty: frame number "
                  "(.cine input: time from the camera trigger, from the file header).",
    "time_offset_ms": "Time of the first frame in ms. 0: time from the first frame (SOI is not known).",
    "gif_fps": "GIF playback speed in frames per second (at most 50).",
    "gif_step": "The GIF uses every Nth frame. Use 4 or more for 400 frames to keep the GIF small.",
}

_NUMERIC = ("half_angle", "diameter", "collection_angle", "focal", "fnumber", "distance", "magnification",
            "saturation", "wavelength", "n_particle")
_LENS = ("focal", "fnumber", "distance", "magnification")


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
    frames: str | None = None
    i0_frames: str | None = None
    dark_frames: str | None = None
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
    use_angle: bool = False  # True: collection_angle is the camera input; the lens fields are ignored
    collection_angle: str | float | None = None
    images_png: bool = False
    images_gif: bool = False
    image_scale: str = "fixed 0–8"
    frame_rate: str | float | None = None
    time_offset_ms: str | float = "0"
    gif_fps: str | float = "10"
    gif_step: str | int = "1"

    def required_fields(self) -> list[str]:
        raw = [] if not _blank(self.i0_frames) else ["i0"]  # I0 frames alone: I0 from the input file
        extra = {"raw": raw, "odmap": ["od_base"], "plvf": ["plvf_unit"]}.get(self.input_type, [])
        return ["input", *extra, "half_angle", "diameter", *self._camera_fields()]

    def _camera_fields(self) -> list[str]:
        if self.use_angle:
            return ["collection_angle"]
        return ["focal", "fnumber", "magnification" if self.use_magnification else "distance"]

    def to_params(self) -> RunParams:
        problems: list[str] = []
        if self.input_type not in ("raw", "odmap", "plvf"):
            problems.append(f"{LABELS['input_type']}: must be raw, odmap or plvf")
        for f in self.required_fields():
            v = getattr(self, f)
            if _blank(clean_path(v) if f in _PATHS else v):
                if f == "i0":
                    problems.append(f"{LABELS['i0']} or {LABELS['i0_frames']}: required")
                else:
                    problems.append(f"{LABELS[f]}: required")
        for f in ("frames", "i0_frames", "dark_frames"):
            v = getattr(self, f)
            if not _blank(v):
                try:
                    FrameRange.parse(v, LABELS[f])
                except ValueError as e:
                    problems.append(str(e))
        vals: dict[str, float | None] = {}
        for f in _NUMERIC:
            v = getattr(self, f)
            if _blank(v):
                continue
            if f == "distance" and self.use_magnification:
                continue
            if f == "magnification" and not self.use_magnification:
                continue
            if (f in _LENS and self.use_angle) or (f == "collection_angle" and not self.use_angle):
                continue  # the other camera mode is hidden and not used
            x = _num(LABELS[f], v, problems)
            if x is not None and f in ("half_angle", "saturation"):
                if x < 0:
                    problems.append(f"{LABELS[f]}: must not be negative")
                    x = None
            elif x is not None and x <= 0:
                problems.append(f"{LABELS[f]}: must be positive")
                x = None
            elif x is not None and f == "collection_angle" and x >= 90:
                problems.append(f"{LABELS[f]}: must be below 90")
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

        def frames(v):
            return None if _blank(v) else str(v).strip()

        return RunParams(
            input_type=self.input_type,
            input=Path(clean_path(self.input)),
            half_angle=vals["half_angle"],
            diameter=vals["diameter"],
            focal=vals.get("focal"),
            fnumber=vals.get("fnumber"),
            key=opt(self.key),
            i0=path(self.i0),
            i0_key=opt(self.i0_key),
            dark=path(self.dark),
            dark_key=opt(self.dark_key),
            frames=frames(self.frames),
            i0_frames=frames(self.i0_frames),
            dark_frames=frames(self.dark_frames),
            roi=opt(self.roi),
            saturation=vals.get("saturation"),
            od_base=opt(self.od_base),
            plvf_unit=opt(self.plvf_unit),
            q_ext=q_ext,
            wavelength=vals.get("wavelength", 525.0),
            n_particle=vals.get("n_particle", 1.395),
            distance=vals.get("distance"),
            magnification=vals.get("magnification"),
            collection_angle=vals.get("collection_angle"),
        )

    def to_image_options(self) -> ImageOptions | None:
        """ImageOptions for the export, or None when no image box is checked."""
        if not (self.images_png or self.images_gif):
            return None
        problems: list[str] = []
        scale = SCALE_CHOICES.get(self.image_scale, self.image_scale)
        if scale not in ("fixed", "auto"):
            problems.append(f"{LABELS['image_scale']}: must be fixed or auto")
        rate = None
        if not _blank(self.frame_rate):
            rate = _num(LABELS["frame_rate"], self.frame_rate, problems)
            if rate is not None and rate <= 0:
                problems.append(f"{LABELS['frame_rate']}: must be positive")
        offset = 0.0 if _blank(self.time_offset_ms) else _num(LABELS["time_offset_ms"], self.time_offset_ms, problems)
        fps = _num(LABELS["gif_fps"], "" if _blank(self.gif_fps) else self.gif_fps, problems)
        if fps is not None and fps <= 0:
            problems.append(f"{LABELS['gif_fps']}: must be positive")
        elif fps is not None and fps > GIF_FPS_MAX:
            problems.append(f"{LABELS['gif_fps']}: must be at most {GIF_FPS_MAX:g} (GIF viewers play faster rates slower)")
        step = _num(LABELS["gif_step"], "" if _blank(self.gif_step) else self.gif_step, problems)
        if step is not None and (step < 1 or step != int(step)):
            problems.append(f"{LABELS['gif_step']}: must be a whole number of 1 or more")
        if problems:
            raise InputError("Fix these fields: " + "; ".join(problems))
        return ImageOptions(png=bool(self.images_png), gif=bool(self.images_gif), scale=scale, gif_fps=fps,
                            gif_step=int(step), frame_rate_hz=rate, time_offset_ms=offset)


def camera_summary(state: FormState, limits: dict) -> tuple[str, bool]:
    """One-line camera summary (theta_c) and whether it is inside the model domain.

    The check uses the exact limits; the message shows them rounded inward.
    """
    names = state._camera_fields()
    missing = [LABELS[f] for f in names if _blank(getattr(state, f))]
    if missing:
        return "Enter " + ", ".join(missing), False
    problems: list[str] = []
    vals = {f: _num(LABELS[f], getattr(state, f), problems) for f in names}
    if problems:
        return problems[0], False
    try:
        if state.use_angle:
            r = from_collection_angle(vals["collection_angle"])
        else:
            r = collection_angle(
                vals["focal"], vals["fnumber"],
                working_distance_mm=None if state.use_magnification else vals["distance"],
                magnification=vals["magnification"] if state.use_magnification else None,
            )
    except ValueError as e:
        return str(e), False
    lo, hi = limits["collection_angle_deg"]
    if not (lo <= r.theta_c_deg <= hi):
        dlo, dhi = display_range(lo, hi)
        return f"θc = {r.theta_c_deg:.6g}° (outside {dlo:.3f}–{dhi:.3f}°)", False
    return f"θc = {r.theta_c_deg:.3f}°", True
