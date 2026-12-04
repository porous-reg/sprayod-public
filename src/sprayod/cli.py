"""Command line entry point: ``sprayod correct ...``."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from .images import GIF_FPS_MAX, ImageOptions
from .io import load_array
from .pipeline import InputError, RunParams, compute, export

_InputError = InputError  # kept for older imports


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sprayod", description="Correct multiple-scattering bias in spray optical depth.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("correct", help="convert a spray file to measured OD, correct it, write results")
    c.add_argument("--input-type", choices=["raw", "odmap", "plvf"])
    c.add_argument("--input", help="input file (.npy .npz .tif .mat .cine) or image folder (png/tif/bmp/jpg)")
    c.add_argument("--key", help="array key for npz/mat input")
    c.add_argument("--frames", metavar="START:STOP[:STEP]",
                   help="input frames to use: 0-based, stop exclusive (e.g. 200:400); default all")
    c.add_argument("--i0", help="reference (no-spray) image, raw only")
    c.add_argument("--i0-key")
    c.add_argument("--i0-frames", metavar="START:STOP[:STEP]",
                   help="raw only: I0 = mean of these frames of --i0, or of the input file when --i0 is not given")
    c.add_argument("--dark", help="dark frame, raw only")
    c.add_argument("--dark-key")
    c.add_argument("--dark-frames", metavar="START:STOP[:STEP]",
                   help="raw only: dark = mean of these frames of --dark, or of the input file when --dark is not given")
    c.add_argument("--roi", help="y0:y1,x0:x1 (raw only; one tau per frame from ROI means)")
    c.add_argument("--od-base", choices=["e", "10"], help="log base of the OD map (required for odmap)")
    c.add_argument("--plvf-unit", choices=["mm", "um"], help="PLVF unit (required for plvf)")
    c.add_argument("--q-ext", default="auto", help="extinction efficiency: a number or 'auto' (Mie)")
    c.add_argument("--wavelength", type=float, default=525.0, help="nm")
    c.add_argument("--n-particle", type=float, default=1.395)
    c.add_argument("--half-angle", type=float, help="diffuser HALF angle in degrees (0-30)")
    c.add_argument("--diameter", type=float, help="droplet diameter in um")
    c.add_argument("--collection-angle", type=float, metavar="DEG",
                   help="collection half-angle θc in degrees, 0.394-3.141; instead of --focal/--fnumber/--distance")
    c.add_argument("--focal", type=float, help="lens focal length in mm")
    c.add_argument("--fnumber", type=float, help="lens F-number")
    g = c.add_mutually_exclusive_group()
    g.add_argument("--distance", type=float, help="working distance in mm")
    g.add_argument("--magnification", type=float)
    c.add_argument("--out", help="output directory")
    c.add_argument("--format", choices=["npz", "tif", "mat"], default="npz")
    c.add_argument("--saturation", type=float, help="raw only: pixels with I0 >= LEVEL get FLAG_SATURATED")
    i = c.add_argument_group("images (display only)")
    i.add_argument("--images", default="", help="comma list of png,gif: frame PNGs and/or a GIF animation")
    i.add_argument("--image-scale", choices=["fixed", "auto"], default="fixed",
                   help="colour scale: fixed 0-8 or auto (0 to the 99th percentile)")
    i.add_argument("--gif-fps", type=float, default=10.0, help="GIF frames per second")
    i.add_argument("--gif-step", type=int, default=1, help="GIF uses every Nth frame")
    i.add_argument("--frame-rate", type=float, help="camera frame rate in Hz (e.g. 67200) for time labels; "
                   ".cine input: default from the file header (time from the camera trigger)")
    i.add_argument("--time-offset-ms", type=float, default=0.0, help="time of the first frame in ms")
    i.add_argument("--times-key", help="key of a 1-D array of frame times in ms in the input npz/mat")
    return p


def _image_options(a: argparse.Namespace) -> ImageOptions | None:
    """Check the image flags (before any work) and build ImageOptions, or None for no images."""
    kinds = [k.strip().lower() for k in a.images.split(",") if k.strip()]
    bad = [k for k in kinds if k not in ("png", "gif")]
    if bad:
        raise InputError(f"--images takes a comma list of png,gif, got {a.images!r}")
    if a.frame_rate is not None and a.times_key is not None:
        raise InputError("give only one of --frame-rate or --times-key")
    if not (math.isfinite(a.gif_fps) and 0 < a.gif_fps <= GIF_FPS_MAX):
        raise InputError(f"--gif-fps must be > 0 and at most {GIF_FPS_MAX:g} (GIF viewers play faster "
                         f"rates slower), got {a.gif_fps}")
    if a.gif_step < 1:
        raise InputError(f"--gif-step must be a whole number >= 1, got {a.gif_step}")
    if a.frame_rate is not None and not (math.isfinite(a.frame_rate) and a.frame_rate > 0):
        raise InputError(f"--frame-rate must be a finite number > 0 (Hz), got {a.frame_rate}")
    if not math.isfinite(a.time_offset_ms):
        raise InputError(f"--time-offset-ms must be a finite number, got {a.time_offset_ms}")
    if a.times_key is not None and a.time_offset_ms != 0:
        raise InputError("--time-offset-ms cannot be used with --times-key (the array gives the times); "
                         "use it with --frame-rate")
    if not kinds:
        return None
    times = None
    if a.times_key is not None:
        t = load_array(Path(a.input), a.times_key)
        if t.ndim == 2 and 1 in t.shape:  # MATLAB 1xN / Nx1
            t = t.ravel()
        if t.ndim != 1:
            raise InputError(f"--times-key {a.times_key!r} must name a 1-D array of times in ms, got shape {t.shape}")
        times = t.astype("float64")
    return ImageOptions(png="png" in kinds, gif="gif" in kinds, scale=a.image_scale, gif_fps=a.gif_fps,
                        gif_step=a.gif_step, frame_rate_hz=a.frame_rate, time_offset_ms=a.time_offset_ms,
                        times_ms=times, times_key=a.times_key)


def _params(a: argparse.Namespace) -> RunParams:
    def path(v):
        return Path(v) if v is not None else None

    try:
        q_ext = float(a.q_ext)
    except ValueError:
        q_ext = a.q_ext  # 'auto' or junk; the pipeline reports junk
    return RunParams(
        input_type=a.input_type, input=Path(a.input), key=a.key, i0=path(a.i0), i0_key=a.i0_key,
        dark=path(a.dark), dark_key=a.dark_key, roi=a.roi, saturation=a.saturation, od_base=a.od_base,
        plvf_unit=a.plvf_unit, q_ext=q_ext, wavelength=a.wavelength, n_particle=a.n_particle,
        half_angle=a.half_angle, diameter=a.diameter, focal=a.focal, fnumber=a.fnumber,
        distance=a.distance, magnification=a.magnification,
        frames=a.frames, i0_frames=a.i0_frames, dark_frames=a.dark_frames, collection_angle=a.collection_angle,
    )


def _run(a: argparse.Namespace) -> tuple[list[str], list[str]]:
    need = {"--input-type": a.input_type, "--input": a.input, "--half-angle": a.half_angle,
            "--diameter": a.diameter, "--out": a.out}  # camera inputs: the pipeline checks them
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise InputError("missing required option(s): " + ", ".join(missing))
    images = _image_options(a)
    out = compute(_params(a))
    report = export(out, Path(a.out), a.format, images=images)
    return out.warnings + report.warnings, report.not_deleted


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)  # unknown flags (e.g. --angle) exit here via argparse
    try:
        warnings, not_deleted = _run(args)
    except (ValueError, OSError, KeyError) as e:  # DomainError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    for name in not_deleted:
        print(f"warning: could not delete old output {name}: file is in use or not writable", file=sys.stderr)
    print(f"wrote results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
