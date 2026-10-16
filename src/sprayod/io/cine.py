"""Phantom .cine files (uncompressed, monochrome, 16-bit storage) through pycine.

Stored images are addressed here by a 0-based index (0 = first stored image).
The camera's image number is ``first_image_no + index``; image 0 is the trigger.
pycine returns each frame flipped upright and scaled from the black..white
level to 0..2**RealBPP - 1 (0-4095 for 12-bit).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .frames import FrameRange

MAX_BYTES = 4 * 1024**3  # largest float32 selection we load at once
_CONTIGUOUS_STEP = 8  # with step <= this, read one block and drop the frames between


def _header(path: Path) -> dict:
    import pycine.file

    return pycine.file.read_header(str(path))


def _check(path: Path, h: dict) -> None:
    bmp, setup = h["bitmapinfoheader"], h["setup"]
    if getattr(bmp, "biCompression", 0):
        raise ValueError(
            f"{path.name}: compressed cine (biCompression={bmp.biCompression}) is not supported; "
            "save the cine uncompressed (16-bit) in Phantom Camera Control")
    bits = getattr(bmp, "biBitCount", 16)
    if getattr(setup, "CFA", 0) or getattr(setup, "bEnableColor", 0) or bits in (24, 48):
        raise ValueError(f"{path.name}: colour cine is not supported; record or save it as monochrome")
    if bits != 16:
        raise ValueError(f"{path.name}: {bits}-bit cine storage is not supported; only 16-bit monochrome cine")


def cine_info(path) -> dict:
    """Header facts of a cine file; refuses compressed and colour files."""
    path = Path(path)
    h = _header(path)
    _check(path, h)
    c, b, s = h["cinefileheader"], h["bitmapinfoheader"], h["setup"]
    return {
        "image_count": int(c.ImageCount),
        "first_image_no": int(c.FirstImageNo),
        "width": int(b.biWidth),
        "height": abs(int(b.biHeight)),
        "bit_depth": int(s.RealBPP),
        "frame_rate_hz": float(s.FrameRate),
        "compression": "none",
    }


def _selection(info: dict, frames: FrameRange | None) -> range:
    n = info["image_count"]
    return frames.indices(n) if frames is not None else range(n)


def image_numbers(path, frames: FrameRange | None) -> np.ndarray:
    """Camera image numbers (relative to the trigger) of the selected frames."""
    info = cine_info(path)
    return info["first_image_no"] + np.asarray(_selection(info, frames), dtype=np.int64)


def _guard(info: dict, idx: range, frames: FrameRange | None) -> None:
    size = len(idx) * info["height"] * info["width"] * 4
    if size > MAX_BYTES:
        flag = frames.flag if frames is not None else "--frames"
        raise ValueError(
            f"{len(idx)} frames of {info['height']}x{info['width']} need {size / 1e9:.1f} GB as float32 "
            f"(limit {MAX_BYTES / 1024**3:.0f} GB); select fewer frames with {flag} start:stop[:step] "
            f"(GUI: the Frames field)")


def load_cine(path, frames: FrameRange | None = None) -> tuple[np.ndarray, int]:
    """(selected frames as float32 (n, H, W), number of stored images); reads only those frames."""
    import pycine.raw

    path = Path(path)
    info = cine_info(path)
    idx = _selection(info, frames)
    _guard(info, idx, frames)
    out = np.empty((len(idx), info["height"], info["width"]), np.float32)

    def read(first: int, count: int):
        # pycine's start_frame is 1-based: 1 is the first stored image
        gen, _, _ = pycine.raw.read_frames(str(path), start_frame=first + 1, count=count)
        return gen

    if idx.step <= _CONTIGUOUS_STEP:
        span = idx[-1] - idx[0] + 1
        k = 0
        for j, a in enumerate(read(idx[0], span)):
            if j % idx.step == 0:
                out[k] = a
                k += 1
    else:
        k = 0
        for i in idx:
            for a in read(i, 1):
                out[k] = a
                k += 1
    if k != len(idx):
        raise ValueError(f"{path.name}: read {k} of {len(idx)} frames; the file may be truncated")
    return out, info["image_count"]
