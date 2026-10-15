"""Command line entry point: ``sprayod correct ...``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import InputError, RunParams, compute, export

_InputError = InputError  # kept for older imports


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
    )


def _run(a: argparse.Namespace) -> tuple[list[str], list[str]]:
    need = {"--input-type": a.input_type, "--input": a.input, "--half-angle": a.half_angle,
            "--diameter": a.diameter, "--focal": a.focal, "--fnumber": a.fnumber, "--out": a.out}
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise InputError("missing required option(s): " + ", ".join(missing))
    out = compute(_params(a))
    report = export(out, Path(a.out), a.format)
    return out.warnings, report.not_deleted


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
