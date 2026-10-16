"""UI-free pipeline shared by the CLI and the GUI: compute() then export()."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

import sprayod
from .camera import CameraResult, equivalent_fstop
from .domain import FLAG_SATURATED, Condition, DomainError
from .engine import CorrectionResult, Corrector
from .export import save_result
from .images import ROI_MESSAGE, ImageOptions, color_limits, images_metadata, remove_images, render_images
from .io import load_array, load_odmap, od_from_raw, plvf_from_tau, tau_from_plvf
from .io.formats import file_list_summary, png_folder_files
from .mie import q_ext as mie_q_ext


class InputError(ValueError):
    pass


@dataclass
class RunParams:
    input_type: Literal["raw", "odmap", "plvf"]
    input: Path
    half_angle: float
    diameter: float
    focal: float
    fnumber: float
    key: str | None = None
    i0: Path | None = None
    i0_key: str | None = None
    dark: Path | None = None
    dark_key: str | None = None
    roi: str | None = None
    saturation: float | None = None
    od_base: Literal["e", "10"] | None = None
    plvf_unit: Literal["mm", "um"] | None = None
    q_ext: float | Literal["auto"] = "auto"
    wavelength: float = 525.0
    n_particle: float = 1.395
    distance: float | None = None
    magnification: float | None = None


@dataclass
class RunOutput:
    params: RunParams
    camera: CameraResult
    condition: Condition
    tau_meas: np.ndarray
    result: CorrectionResult
    plvf_true: np.ndarray | None
    metadata: dict
    warnings: list[str]
    support: tuple[float, float]  # measured-tau (lo, hi) the table is fitted on for this condition


@dataclass
class ExportReport:
    files: list[Path]
    not_deleted: list[str]
    images: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_roi(text: str) -> tuple[slice, slice]:
    try:
        ys, xs = text.split(",")
        y0, y1 = (int(v) for v in ys.split(":"))
        x0, x1 = (int(v) for v in xs.split(":"))
    except ValueError:
        raise InputError(f"--roi must look like y0:y1,x0:x1, got {text!r}") from None
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise InputError(f"--roi ranges must be non-empty and non-negative, got {text!r}")
    return slice(y0, y1), slice(x0, x1)


def saturation_mask(i0: np.ndarray, level: float, tau_shape: tuple, roi) -> np.ndarray:
    """True where the I0 pixel is saturated, shaped like tau.

    ROI mode: a frame is flagged when any I0 pixel inside the ROI is saturated.
    """
    sat = np.asarray(i0) >= level
    if roi is None:
        return np.broadcast_to(sat, tau_shape)
    sat = np.broadcast_to(sat, (tau_shape[0],) + sat.shape[-2:])
    return sat[(slice(None), *roi)].any(axis=(1, 2))


def load_frames(path, key: str | None, flag: str) -> np.ndarray:
    """Load a 2-D image or a 3-D stack (frames, H, W); other shapes are an input error."""
    arr = load_array(Path(path), key)
    if arr.ndim not in (2, 3):
        raise InputError(f"{flag} must be a 2-D image or a 3-D stack (frames, H, W), got shape {arr.shape}")
    return arr


def average_stack(arr: np.ndarray, n: int) -> tuple[np.ndarray, int | None]:
    """A (m, H, W) reference stack with m != n frames (m > 1) is averaged to one (H, W) frame.

    Returns (array, m) when averaged, else (array, None). With m == n the
    stack is kept and used frame by frame.
    """
    if arr.ndim == 3 and arr.shape[0] not in (1, n):
        return arr.mean(axis=0, dtype=np.float64).astype(np.float32), arr.shape[0]
    return arr, None


def _validate(p: RunParams) -> float | None:
    """Check input-type-specific options; return a numeric q_ext or None for 'auto'."""
    if p.distance is None and p.magnification is None:
        raise InputError("give one of --distance or --magnification")
    t = p.input_type
    if t not in ("raw", "odmap", "plvf"):
        raise InputError(f"unknown input type {t!r}")
    if t == "odmap" and p.od_base is None:
        raise InputError("--od-base {e,10} is required for --input-type odmap (confusing them is a 2.3x error)")
    if t == "plvf" and p.plvf_unit is None:
        raise InputError("--plvf-unit {mm,um} is required for --input-type plvf")
    if t == "raw" and p.i0 is None:
        raise InputError("--i0 is required for --input-type raw")
    if t != "raw":
        for flag, v in (("--i0", p.i0), ("--dark", p.dark), ("--roi", p.roi), ("--saturation", p.saturation)):
            if v is not None:
                raise InputError(f"{flag} is only valid for --input-type raw")
    for flag, v in (("--wavelength", p.wavelength), ("--n-particle", p.n_particle)):
        if not (math.isfinite(v) and v > 0):
            raise InputError(f"{flag} must be a finite number > 0, got {v}")
    if p.q_ext == "auto":
        return None
    try:
        q = float(p.q_ext)
    except (TypeError, ValueError):
        raise InputError(f"--q-ext must be a number or 'auto', got {p.q_ext!r}") from None
    if not (math.isfinite(q) and q > 0):
        raise InputError(f"--q-ext must be a finite number > 0, got {p.q_ext!r}")
    return q


def compute(
    params: RunParams,
    progress: Callable[[float, str], None] | None = None,
    corrector: Corrector | None = None,
) -> RunOutput:
    """Load, convert to measured OD, correct. Writes nothing."""
    a = params

    def report(frac: float, stage: str) -> None:
        if progress is not None:
            progress(frac, stage)

    report(0.0, "load")
    q_user = _validate(a)
    roi = parse_roi(a.roi) if a.roi else None
    cam = equivalent_fstop(a.focal, a.fnumber, a.distance, a.magnification)
    cond = Condition(a.half_angle, cam.n_eq, a.diameter)
    corrector = corrector or Corrector()
    d = corrector.domain
    try:
        d.check(cond)
    except DomainError as e:
        lim = d.limits()
        ha, n, dm = lim["half_angle_deg"], lim["n_eq"], lim["diameter_um"]
        raise DomainError(
            f"{e}. Validated ranges: half-angle {ha[0]:g}–{ha[1]:g} deg, "
            f"equivalent F-stop {n[0]:g}–{n[1]:g}, diameter {dm[0]:g}–{dm[1]:g} um"
        ) from None
    warnings = d.warnings(a.wavelength, a.n_particle)

    q = q_user if q_user is not None else float(mie_q_ext(a.diameter, a.wavelength, a.n_particle))
    data = load_frames(a.input, a.key, "--input")
    if roi is not None:
        h, w = data.shape[-2:]
        ys, xs = roi
        if not (ys.stop <= h and xs.stop <= w):
            raise InputError(f"--roi {a.roi} exceeds the image size {h}x{w} (height x width)")
    report(0.2, "convert")
    sat = None
    averaged: dict[str, int] = {}
    if a.input_type == "raw":
        n = data.shape[0] if data.ndim == 3 else 1
        i0_in = load_frames(a.i0, a.i0_key, "--i0")
        i0, m = average_stack(i0_in, n)
        if m is not None:
            averaged["i0_frames_averaged"] = m
        dark = None
        if a.dark:
            dark, m = average_stack(load_frames(a.dark, a.dark_key, "--dark"), n)
            if m is not None:
                averaged["dark_frames_averaged"] = m
        tau_meas, _ = od_from_raw(data, i0, dark, roi)
        if a.saturation is not None:
            # an averaged I0 hides one saturated frame, so test every I0 frame
            sat_i0 = i0_in.max(axis=0) if "i0_frames_averaged" in averaged else i0
            sat = saturation_mask(sat_i0, a.saturation, tau_meas.shape, roi)
    elif a.input_type == "odmap":
        tau_meas = load_odmap(data, a.od_base)
    else:
        tau_meas = tau_from_plvf(data, a.diameter, q, a.plvf_unit)
    if tau_meas.ndim == 2:
        tau_meas = tau_meas[None]

    report(0.4, "correct")
    res = corrector.correct(tau_meas, cond, progress=lambda f: report(0.4 + 0.55 * f, "correct"))
    if sat is not None:
        res.flags[sat] |= FLAG_SATURATED
        res.flag_fraction = float(np.count_nonzero(res.flags)) / res.flags.size if res.flags.size else 0.0
    plvf_true = None
    if a.input_type == "plvf":
        plvf_true = plvf_from_tau(res.tau_true, a.diameter, q, a.plvf_unit).astype(np.float32)

    arguments = {f.name: getattr(a, f.name) for f in fields(a)}
    arguments = {k: (str(v) if isinstance(v, Path) else v) for k, v in arguments.items()}
    meta = {
        "arguments": arguments,
        "camera": asdict(cam),
        "half_angle_deg": a.half_angle,
        "diameter_um": a.diameter,
        "q_ext": q,
        "warnings": warnings,
        "flag_fraction": res.flag_fraction,
        "sprayod_version": sprayod.__version__,
        "model_sha256": corrector.model_sha256,
        "card_sha256": corrector.card_sha256,
        **averaged,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "units": "tau = -ln(I/I0), natural log",
    }
    for name, path in (("input", a.input), ("i0", a.i0), ("dark", a.dark)):
        if path is not None and Path(path).is_dir():  # PNG folder: record the frame order used
            meta[f"{name}_files"] = file_list_summary(png_folder_files(Path(path)))
    report(1.0, "done")
    return RunOutput(a, cam, cond, tau_meas, res, plvf_true, meta, warnings, d.support(cond))


def export(
    output: RunOutput,
    out_dir: Path,
    fmt: Literal["npz", "tif", "mat"] = "npz",
    images: ImageOptions | None = None,
    progress: Callable[[float], None] | None = None,
) -> ExportReport:
    """Write the result (save_result), then the frame PNGs / GIF when ``images`` is given.

    ``progress`` gets the image fraction 0-1. ROI-mode results have no images:
    they are skipped with a warning in the report. Image options are checked
    against the data before anything is written.
    """
    meta = {**output.metadata, "arguments": {**output.metadata["arguments"], "out": str(out_dir), "format": fmt}}
    warnings: list[str] = []
    tau_true = output.result.tau_true
    if images is not None and tau_true.ndim != 3:
        warnings.append(f"no images written: {ROI_MESSAGE}")
        images = None
    limits = None
    if images is not None:
        limits = color_limits(tau_true, images.scale)
        meta["images"] = images_metadata(images, tau_true, limits)
    files, not_deleted = save_result(
        Path(out_dir), output.result, meta, fmt, output.plvf_true, tau_meas=output.tau_meas
    )
    written: list[Path] = []
    if images is not None:
        written = render_images(output.tau_meas, tau_true, Path(out_dir), images, progress,
                                limits=limits, not_deleted=not_deleted)
    else:  # no images this time: earlier ones would mix runs in the folder
        not_deleted += remove_images(Path(out_dir))
    return ExportReport(files, not_deleted, written, warnings)
