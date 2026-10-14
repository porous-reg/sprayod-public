"""Command line entry point: ``sprayod correct ...``."""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sprayod
from .camera import equivalent_fstop
from .domain import FLAG_SATURATED, Condition, DomainError
from .engine import Corrector
from .export import save_result
from .io import load_array, load_odmap, od_from_raw, plvf_from_tau, tau_from_plvf
from .io.formats import file_list_summary, png_folder_files
from .mie import q_ext as mie_q_ext


class _InputError(ValueError):
    pass


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sprayod", description="Correct multiple-scattering bias in spray optical depth.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("correct", help="convert a spray file to measured OD, correct it, write results")
    c.add_argument("--input-type", choices=["raw", "odmap", "plvf"])
    c.add_argument("--input", help="input file or PNG folder")
    c.add_argument("--key", help="array key for npz/mat input")
    c.add_argument("--i0", help="reference (no-spray) image, raw only")
    c.add_argument("--i0-key")
    c.add_argument("--dark", help="dark frame, raw only")
    c.add_argument("--dark-key")
    c.add_argument("--roi", help="y0:y1,x0:x1 (raw only; one tau per frame from ROI means)")
    c.add_argument("--od-base", choices=["e", "10"], help="log base of the OD map (required for odmap)")
    c.add_argument("--plvf-unit", choices=["mm", "um"], help="PLVF unit (required for plvf)")
    c.add_argument("--q-ext", default="auto", help="extinction efficiency: a number or 'auto' (Mie)")
    c.add_argument("--wavelength", type=float, default=525.0, help="nm")
    c.add_argument("--n-particle", type=float, default=1.395)
    c.add_argument("--half-angle", type=float, help="diffuser HALF angle in degrees (0-30)")
    c.add_argument("--diameter", type=float, help="droplet diameter in um")
    c.add_argument("--focal", type=float, help="lens focal length in mm")
    c.add_argument("--fnumber", type=float, help="lens F-number")
    g = c.add_mutually_exclusive_group()
    g.add_argument("--distance", type=float, help="working distance in mm")
    g.add_argument("--magnification", type=float)
    c.add_argument("--out", help="output directory")
    c.add_argument("--format", choices=["npz", "tif", "mat"], default="npz")
    c.add_argument("--saturation", type=float, help="raw only: pixels with I0 >= LEVEL get FLAG_SATURATED")
    return p


def _parse_roi(text: str) -> tuple[slice, slice]:
    try:
        ys, xs = text.split(",")
        y0, y1 = (int(v) for v in ys.split(":"))
        x0, x1 = (int(v) for v in xs.split(":"))
    except ValueError:
        raise _InputError(f"--roi must look like y0:y1,x0:x1, got {text!r}") from None
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise _InputError(f"--roi ranges must be non-empty and non-negative, got {text!r}")
    return slice(y0, y1), slice(x0, x1)


def _validate(a: argparse.Namespace) -> float | None:
    """Check input-type-specific options; return a numeric q_ext or None for 'auto'."""
    need = {"--input-type": a.input_type, "--input": a.input, "--half-angle": a.half_angle,
            "--diameter": a.diameter, "--focal": a.focal, "--fnumber": a.fnumber, "--out": a.out}
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise _InputError("missing required option(s): " + ", ".join(missing))
    if a.distance is None and a.magnification is None:
        raise _InputError("give one of --distance or --magnification")
    t = a.input_type
    if t == "odmap" and a.od_base is None:
        raise _InputError("--od-base {e,10} is required for --input-type odmap (confusing them is a 2.3x error)")
    if t == "plvf" and a.plvf_unit is None:
        raise _InputError("--plvf-unit {mm,um} is required for --input-type plvf")
    if t == "raw" and a.i0 is None:
        raise _InputError("--i0 is required for --input-type raw")
    if t != "raw":
        for flag, v in (("--i0", a.i0), ("--dark", a.dark), ("--roi", a.roi), ("--saturation", a.saturation)):
            if v is not None:
                raise _InputError(f"{flag} is only valid for --input-type raw")
    for flag, v in (("--wavelength", a.wavelength), ("--n-particle", a.n_particle)):
        if not (math.isfinite(v) and v > 0):
            raise _InputError(f"{flag} must be a finite number > 0, got {v}")
    if a.q_ext == "auto":
        return None
    try:
        q = float(a.q_ext)
    except ValueError:
        raise _InputError(f"--q-ext must be a number or 'auto', got {a.q_ext!r}") from None
    if not (math.isfinite(q) and q > 0):
        raise _InputError(f"--q-ext must be a finite number > 0, got {a.q_ext!r}")
    return q


def _saturation_mask(i0: np.ndarray, level: float, tau_shape: tuple, roi) -> np.ndarray:
    """True where the I0 pixel is saturated, shaped like tau.

    ROI mode: a frame is flagged when any I0 pixel inside the ROI is saturated.
    """
    sat = np.asarray(i0) >= level
    if roi is None:
        return np.broadcast_to(sat, tau_shape)
    sat = np.broadcast_to(sat, (tau_shape[0],) + sat.shape[-2:])
    return sat[(slice(None), *roi)].any(axis=(1, 2))


def _load_frames(path: str, key: str | None, flag: str) -> np.ndarray:
    """Load a 2-D image or a 3-D stack (frames, H, W); other shapes are an input error."""
    arr = load_array(Path(path), key)
    if arr.ndim not in (2, 3):
        raise _InputError(f"{flag} must be a 2-D image or a 3-D stack (frames, H, W), got shape {arr.shape}")
    return arr


def _average_stack(arr: np.ndarray, n: int) -> tuple[np.ndarray, int | None]:
    """A (m, H, W) reference stack with m != n frames (m > 1) is averaged to one (H, W) frame.

    Returns (array, m) when averaged, else (array, None). With m == n the
    stack is kept and used frame by frame.
    """
    if arr.ndim == 3 and arr.shape[0] not in (1, n):
        return arr.mean(axis=0, dtype=np.float64).astype(np.float32), arr.shape[0]
    return arr, None


def _run(a: argparse.Namespace) -> list[str]:
    q_user = _validate(a)
    roi = _parse_roi(a.roi) if a.roi else None
    cam = equivalent_fstop(a.focal, a.fnumber, a.distance, a.magnification)
    cond = Condition(a.half_angle, cam.n_eq, a.diameter)
    corrector = Corrector()
    d = corrector.domain
    try:
        d.check(cond)
    except DomainError as e:
        raise DomainError(
            f"{e}. Validated ranges: half-angle {d._ha[0]:g}–{d._ha[1]:g} deg, "
            f"equivalent F-stop {d._n[0]:g}–{d._n[1]:g}, diameter {d._d[0]:g}–{d._d[1]:g} um"
        ) from None
    warnings = d.warnings(a.wavelength, a.n_particle)

    q = q_user if q_user is not None else float(mie_q_ext(a.diameter, a.wavelength, a.n_particle))
    data = _load_frames(a.input, a.key, "--input")
    if roi is not None:
        h, w = data.shape[-2:]
        ys, xs = roi
        if not (ys.stop <= h and xs.stop <= w):
            raise _InputError(f"--roi {a.roi} exceeds the image size {h}x{w} (height x width)")
    sat = None
    averaged: dict[str, int] = {}
    if a.input_type == "raw":
        n = data.shape[0] if data.ndim == 3 else 1
        i0_in = _load_frames(a.i0, a.i0_key, "--i0")
        i0, m = _average_stack(i0_in, n)
        if m is not None:
            averaged["i0_frames_averaged"] = m
        dark = None
        if a.dark:
            dark, m = _average_stack(_load_frames(a.dark, a.dark_key, "--dark"), n)
            if m is not None:
                averaged["dark_frames_averaged"] = m
        tau_meas, _ = od_from_raw(data, i0, dark, roi)
        if a.saturation is not None:
            # an averaged I0 hides one saturated frame, so test every I0 frame
            sat_i0 = i0_in.max(axis=0) if "i0_frames_averaged" in averaged else i0
            sat = _saturation_mask(sat_i0, a.saturation, tau_meas.shape, roi)
    elif a.input_type == "odmap":
        tau_meas = load_odmap(data, a.od_base)
    else:
        tau_meas = tau_from_plvf(data, a.diameter, q, a.plvf_unit)
    if tau_meas.ndim == 2:
        tau_meas = tau_meas[None]

    res = corrector.correct(tau_meas, cond)
    if sat is not None:
        res.flags[sat] |= FLAG_SATURATED
        res.flag_fraction = float(np.count_nonzero(res.flags)) / res.flags.size if res.flags.size else 0.0
    plvf_true = None
    if a.input_type == "plvf":
        plvf_true = plvf_from_tau(res.tau_true, a.diameter, q, a.plvf_unit).astype(np.float32)

    meta = {
        "arguments": {k: v for k, v in vars(a).items()},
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
    save_result(Path(a.out), res, meta, a.format, plvf_true, tau_meas=tau_meas)
    return warnings


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)  # unknown flags (e.g. --angle) exit here via argparse
    try:
        warnings = _run(args)
    except (ValueError, OSError, KeyError) as e:  # DomainError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
