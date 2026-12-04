"""UI-free pipeline shared by the CLI and the GUI: compute() then export()."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

import sprayod
from .camera import CameraResult, collection_angle, from_collection_angle
from .domain import FLAG_SATURATED, Condition, DomainError, display_range
from .engine import CorrectionResult, Corrector
from .export import save_result
from .images import (
    ROI_MESSAGE, ImageOptions, color_limits, header_time_options, images_metadata, remove_images, render_images,
)
from .io import FrameRange, load_odmap, load_stack, od_from_raw, plvf_from_tau, tau_from_plvf
from .io.formats import JPEG_WARNING, file_list_summary, image_folder_files, image_folder_kind
from .mie import q_ext as mie_q_ext


class InputError(ValueError):
    pass


@dataclass
class RunParams:
    input_type: Literal["raw", "odmap", "plvf"]
    input: Path
    half_angle: float
    diameter: float
    focal: float | None = None  # lens input: focal, fnumber and distance or magnification
    fnumber: float | None = None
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
    frames: str | None = None  # input frames "start:stop[:step]", 0-based, stop exclusive
    i0_frames: str | None = None  # I0 from these frames of --i0, or of the input when --i0 is not given
    dark_frames: str | None = None  # dark from these frames of --dark, or of the input when --dark is not given
    collection_angle: float | None = None  # collection half-angle theta_c in deg, instead of the lens input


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
    frame_times_ms: np.ndarray | None = None  # .cine input: image number / header frame rate, from the trigger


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


def frame_range(text: str | None, flag: str) -> FrameRange | None:
    """Parse a "start:stop[:step]" option; None stays None. Errors are InputError naming ``flag``."""
    if text is None:
        return None
    try:
        return FrameRange.parse(text, flag)
    except ValueError as e:
        raise InputError(str(e)) from None


def load_frames(path, key: str | None, flag: str, frames: FrameRange | None = None,
                frames_flag: str = "--frames") -> tuple[np.ndarray, int]:
    """Load a 2-D image or a 3-D stack (frames, H, W) -> (array, frame count of the file).

    Other shapes are an input error. ``frames_flag`` names the frame option in
    the .cine memory-guard message.
    """
    try:
        arr, total = load_stack(Path(path), key, frames, frames_flag)
    except (KeyError, OSError):
        raise
    except ValueError as e:
        raise InputError(f"{flag}: {e}") from None
    if arr.ndim not in (2, 3):
        raise InputError(f"{flag} must be a 2-D image or a 3-D stack (frames, H, W), got shape {arr.shape}")
    return arr, total


def average_stack(arr: np.ndarray, n: int) -> tuple[np.ndarray, int | None]:
    """A (m, H, W) reference stack with m != n frames (m > 1) is averaged to one (H, W) frame.

    Returns (array, m) when averaged, else (array, None). With m == n the
    stack is kept and used frame by frame.
    """
    if arr.ndim == 3 and arr.shape[0] not in (1, n):
        return arr.mean(axis=0, dtype=np.float64).astype(np.float32), arr.shape[0]
    return arr, None


def _reference_file(a: RunParams, kind: str) -> tuple[Path | None, str | None, bool]:
    """(path, key, from the input file?) of the I0 or dark reference; path None when there is none."""
    path, frames = getattr(a, kind), getattr(a, f"{kind}_frames")
    if path is not None:
        return Path(path), getattr(a, f"{kind}_key"), False
    if frames is not None:
        return Path(a.input), a.key, True
    return None, None, False


def _load_reference(a: RunParams, kind: str, n: int, input_range: range | None):
    """I0 or dark ('i0' / 'dark') from its own file or from frames of the input file.

    Returns (reference, every frame read, source metadata, warnings). Selected
    frames (--i0-frames / --dark-frames, of the input or of a separate file) are
    always averaged to one frame; a separate file without a frame range follows
    average_stack (averaged unless it has 1 or n frames).
    """
    path, key, same = _reference_file(a, kind)
    text = getattr(a, f"{kind}_frames")
    fr = frame_range(text, f"--{kind}-frames")
    stack, total = load_frames(path, key, "--input" if same else f"--{kind}", fr, f"--{kind}-frames")
    if same or fr is not None:  # selected frames are always averaged to one frame
        ref = stack.mean(axis=0, dtype=np.float64).astype(np.float32) if stack.ndim == 3 else stack
        m = stack.shape[0] if stack.ndim == 3 else 1
    else:
        ref, m = average_stack(stack, n)
    source = {"file": str(path), "key": key, "same_as_input": same, "frames": text,
              "frames_read": stack.shape[0] if stack.ndim == 3 else 1, "frames_averaged": m,
              "file_frame_count": total}
    if _is_cine(path):
        from .io.cine import VALUES_NOTE

        source["values"] = VALUES_NOTE
    warnings = []
    if same and input_range is not None:
        used = fr.indices(total) if fr is not None else range(total)
        if set(used) & set(input_range):
            warnings.append(f"the {kind} frames overlap the input frames (--{kind}-frames {text}, "
                            f"--frames {a.frames or 'all'}); the reference should have no spray")
    return ref, stack, source, warnings


def _folder_records(a: RunParams) -> tuple[dict, list[str]]:
    """file lists of image-folder inputs (the frames used, in order) and the JPEG warnings."""
    out: dict = {}
    warnings: list[str] = []
    items = [("input", Path(a.input), a.frames, "--frames")]
    if a.input_type == "raw":
        for kind in ("i0", "dark"):
            path, _, _ = _reference_file(a, kind)
            items.append((kind, path, getattr(a, f"{kind}_frames"), f"--{kind}-frames"))
    for name, path, text, flag in items:
        if path is None or not path.is_dir():
            continue
        files = image_folder_files(path)
        fr = frame_range(text, flag)
        out[f"{name}_files"] = file_list_summary([files[i] for i in fr.indices(len(files))] if fr else files)
        if image_folder_kind(path) == "jpg":
            msg = f"{path.name} ({name}): {JPEG_WARNING}"
            if msg not in warnings:
                warnings.append(msg)
    return out, warnings


def _validate(p: RunParams) -> float | None:
    """Check input-type-specific options; return a numeric q_ext or None for 'auto'."""
    lens = (p.focal, p.fnumber, p.distance, p.magnification)
    if p.collection_angle is not None and any(v is not None for v in lens):
        raise InputError("give either the collection angle or the lens "
                         "(focal, F-number and distance or magnification), not both")
    if p.collection_angle is None and (p.focal is None or p.fnumber is None):
        raise InputError("give the collection angle, or the lens focal length and F-number "
                         "(with distance or magnification)")
    if p.collection_angle is None and p.distance is None and p.magnification is None:
        raise InputError("give one of --distance or --magnification")
    t = p.input_type
    if t not in ("raw", "odmap", "plvf"):
        raise InputError(f"unknown input type {t!r}")
    if t == "odmap" and p.od_base is None:
        raise InputError("--od-base {e,10} is required for --input-type odmap (confusing them is a 2.3x error)")
    if t == "plvf" and p.plvf_unit is None:
        raise InputError("--plvf-unit {mm,um} is required for --input-type plvf")
    if t == "raw" and p.i0 is None and p.i0_frames is None:
        raise InputError("--i0 or --i0-frames is required for --input-type raw "
                         "(--i0-frames without --i0 takes the I0 frames from the input file)")
    if t != "raw":
        for flag, v in (("--i0", p.i0), ("--dark", p.dark), ("--roi", p.roi), ("--saturation", p.saturation),
                        ("--i0-frames", p.i0_frames), ("--dark-frames", p.dark_frames)):
            if v is not None:
                raise InputError(f"{flag} is only valid for --input-type raw")
    for text, flag in ((p.frames, "--frames"), (p.i0_frames, "--i0-frames"), (p.dark_frames, "--dark-frames")):
        frame_range(text, flag)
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


def camera_of(p: RunParams) -> CameraResult:
    """Camera of the run: the collection angle given directly, else from the lens."""
    if p.collection_angle is not None:
        return from_collection_angle(p.collection_angle)
    return collection_angle(p.focal, p.fnumber, p.distance, p.magnification)


def _is_cine(path) -> bool:
    return path is not None and Path(path).suffix.lower() == ".cine" and not Path(path).is_dir()


def _cine_record(a: RunParams, fr: FrameRange | None) -> tuple[dict | None, np.ndarray | None]:
    """metadata block and frame times (ms from the trigger) for a .cine input, else (None, None)."""
    path = Path(a.input)
    if not _is_cine(path):
        return None, None
    from .io.cine import cine_info, image_numbers

    info = cine_info(path)
    nums = image_numbers(path, fr)
    block = {**info, "first_selected_image_no": int(nums[0]), "last_selected_image_no": int(nums[-1]),
             "image_number_note": "image 0 is the camera trigger"}
    times = 1000.0 * nums / info["frame_rate_hz"] if info["frame_rate_hz"] > 0 else None
    return block, times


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
    cam = camera_of(a)
    cond = Condition(a.half_angle, cam.n_eq, a.diameter)  # the LUT axis stays the reference F-stop
    corrector = corrector or Corrector()
    d = corrector.domain
    try:
        d.check(cond)  # exact check on the internal F; messages use theta_c
    except DomainError as e:
        lim = d.limits()
        ha, n, dm = lim["half_angle_deg"], lim["n_eq"], lim["diameter_um"]
        th = display_range(*lim["collection_angle_deg"])
        what = str(e)
        if ha[0] <= cond.half_angle_deg <= ha[1] and not (n[0] <= cond.n_eq <= n[1]):
            what = f"collection angle {cam.theta_c_deg:g} deg outside the validated range"
        raise DomainError(
            f"{what}. Validated ranges: half-angle {ha[0]:g}–{ha[1]:g} deg, "
            f"collection angle {th[0]:.3f}–{th[1]:.3f} deg, diameter {dm[0]:g}–{dm[1]:g} um"
        ) from None
    warnings = d.warnings(a.wavelength, a.n_particle)

    q = q_user if q_user is not None else float(mie_q_ext(a.diameter, a.wavelength, a.n_particle))
    fr = frame_range(a.frames, "--frames")
    data, total = load_frames(a.input, a.key, "--input", fr, "--frames")
    input_range = (fr.indices(total) if fr is not None else range(total)) if data.ndim == 3 else None
    if roi is not None:
        h, w = data.shape[-2:]
        ys, xs = roi
        if not (ys.stop <= h and xs.stop <= w):
            raise InputError(f"--roi {a.roi} exceeds the image size {h}x{w} (height x width)")
    report(0.2, "convert")
    sat = None
    averaged: dict[str, int] = {}
    sources: dict[str, dict] = {}
    if a.input_type == "raw":
        n = data.shape[0] if data.ndim == 3 else 1
        i0, i0_in, sources["i0_source"], w = _load_reference(a, "i0", n, input_range)
        warnings += w
        if sources["i0_source"]["frames_averaged"] is not None:
            averaged["i0_frames_averaged"] = sources["i0_source"]["frames_averaged"]
        dark = None
        if a.dark is not None or a.dark_frames is not None:
            dark, _, sources["dark_source"], w = _load_reference(a, "dark", n, input_range)
            warnings += w
            if sources["dark_source"]["frames_averaged"] is not None:
                averaged["dark_frames_averaged"] = sources["dark_source"]["frames_averaged"]
        tau_meas, _ = od_from_raw(data, i0, dark, roi)
        level, sat_source = a.saturation, "--saturation"
        i0_path, _, _ = _reference_file(a, "i0")
        if level is None and _is_cine(i0_path):
            from .io.cine import saturation_level

            level, sat_source = saturation_level(i0_path), "cine header: WhiteLevel - BlackLevel"
        if level is not None:
            # an averaged I0 hides one saturated frame, so test every I0 frame
            sat_i0 = i0_in.max(axis=0) if i0_in.ndim == 3 and i0.ndim == 2 else i0
            sat = saturation_mask(sat_i0, level, tau_meas.shape, roi)
            sources["saturation"] = {"level": level, "source": sat_source,
                                     "units": "same as the I0 values (cine: counts above BlackLevel)"}
    elif a.input_type == "odmap":
        tau_meas = load_odmap(data, a.od_base)
    else:
        tau_meas = tau_from_plvf(data, a.diameter, q, a.plvf_unit)
    if tau_meas.ndim == 2:
        tau_meas = tau_meas[None]
    files, w = _folder_records(a)
    warnings += w
    cine_block, times = _cine_record(a, fr)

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
        "camera": cam.metadata(),
        "half_angle_deg": a.half_angle,
        "diameter_um": a.diameter,
        "q_ext": q,
        "warnings": warnings,
        "flag_fraction": res.flag_fraction,
        "sprayod_version": sprayod.__version__,
        "engine": corrector.engine,
        "model_sha256": corrector.model_sha256,
        "card_sha256": corrector.card_sha256,
        **averaged,
        **sources,
        "input_frames": {"frames": a.frames, "frames_used": data.shape[0] if data.ndim == 3 else 1,
                         "file_frame_count": total},
        **files,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "units": "tau = -ln(I/I0), natural log",
    }
    if cine_block is not None:
        meta["input_cine"] = cine_block
    report(1.0, "done")
    return RunOutput(a, cam, cond, tau_meas, res, plvf_true, meta, warnings, d.support(cond), times)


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
    against the data before anything is written. A .cine input without a frame
    rate or times array gets its frame times from the cine header.
    """
    meta = {**output.metadata, "arguments": {**output.metadata["arguments"], "out": str(out_dir), "format": fmt}}
    warnings: list[str] = []
    tau_true = output.result.tau_true
    if images is not None and tau_true.ndim != 3:
        warnings.append(f"no images written: {ROI_MESSAGE}")
        images = None
    limits = None
    if images is not None:
        images = header_time_options(images, output)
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
