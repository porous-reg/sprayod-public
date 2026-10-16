"""Phantom .cine files: uncompressed, monochrome, 16-bit storage.

The header is parsed with pycine's ctypes structures; the frames are read
directly from the file. Each frame is returned as float32 ``raw counts -
BlackLevel`` (no clipping, no rounding; values below the black level stay
negative), flipped upright (the same orientation as pycine).

Stored images are addressed here by a 0-based index (0 = first stored image).
The camera's image number is ``first_image_no + index``; image 0 is the trigger.
"""
from __future__ import annotations

import ctypes
import functools
import struct
from pathlib import Path

import numpy as np

from .frames import FrameRange

MAX_BYTES = 4 * 1024**3  # largest float32 selection we load at once
VALUES_NOTE = "values = raw counts - BlackLevel (float32, not clipped)"
_CINE_TYPE = 0x4943  # b"CI"
# GUI label of each frame option, for messages
GUI_FIELD = {"--frames": "Frames", "--i0-frames": "I0 frames", "--dark-frames": "Dark frames"}


def _bad(path: Path, why: str) -> ValueError:
    return ValueError(f"{path.name}: not a readable Phantom cine file ({why})")


@functools.lru_cache(maxsize=16)
def _header_cached(path: str, mtime_ns: int, size: int) -> dict:
    from pycine import cine as pc

    p = Path(path)
    with open(p, "rb") as f:
        cfh, bih, setup = pc.CINEFILEHEADER(), pc.BITMAPINFOHEADER(), pc.SETUP()
        if f.readinto(cfh) != ctypes.sizeof(cfh) or cfh.Type != _CINE_TYPE:
            raise _bad(p, "no cine file header")
        if f.readinto(bih) != ctypes.sizeof(bih):
            raise _bad(p, "file too short for the bitmap header")
        if not (0 < cfh.OffSetup < size):
            raise _bad(p, "setup offset outside the file")
        f.seek(cfh.OffSetup)
        if f.readinto(setup) != ctypes.sizeof(setup):
            raise _bad(p, "file too short for the setup block")
        n = int(cfh.ImageCount)
        if n <= 0:
            raise _bad(p, "the header says 0 images")
        if cfh.OffImageOffsets + 8 * n > size:
            raise _bad(p, f"the image offset table for {n} images is outside the file")
        f.seek(cfh.OffImageOffsets)
        offsets = np.frombuffer(f.read(8 * n), dtype="<i8").copy()
    w, h = int(bih.biWidth), abs(int(bih.biHeight))
    if w <= 0 or h <= 0:
        raise _bad(p, f"image size {w}x{h}")
    if offsets.min() < 0 or offsets.max() >= size:
        raise _bad(p, "image offsets outside the file (truncated file?)")
    return {
        "image_count": n,
        "first_image_no": int(cfh.FirstImageNo),
        "width": w,
        "height": h,
        "bit_depth": int(setup.RealBPP),
        "frame_rate_hz": float(setup.FrameRate),
        "black_level": int(setup.BlackLevel),
        "white_level": int(setup.WhiteLevel),
        "_bits": int(bih.biBitCount),
        "_compression": int(bih.biCompression),
        "_colour": bool(getattr(setup, "CFA", 0) or getattr(setup, "bEnableColor", 0)),
        "_offsets": offsets,
        "_size": size,
    }


def _header(path: Path) -> dict:
    """Parsed header, cached per file (path, modification time, size)."""
    st = path.stat()
    try:
        return _header_cached(str(path.resolve()), st.st_mtime_ns, st.st_size)
    except ValueError:
        raise
    except (struct.error, IndexError, OverflowError, MemoryError) as e:
        raise _bad(path, f"{type(e).__name__}: {e}") from None


def _check(path: Path, h: dict) -> None:
    if h["_compression"]:
        raise ValueError(
            f"{path.name}: compressed cine (biCompression={h['_compression']}) is not supported; "
            "save the cine uncompressed (16-bit) in Phantom Camera Control")
    if h["_colour"] or h["_bits"] in (24, 48):
        raise ValueError(f"{path.name}: colour cine is not supported; record or save it as monochrome")
    if h["_bits"] != 16:
        raise ValueError(f"{path.name}: {h['_bits']}-bit cine storage is not supported; "
                         "only 16-bit uncompressed monochrome cine")


def cine_info(path) -> dict:
    """Header facts of a cine file; refuses unreadable, compressed, colour and non-16-bit files."""
    path = Path(path)
    h = _header(path)
    _check(path, h)
    info = {k: v for k, v in h.items() if not k.startswith("_")}
    info["real_bpp"] = info["bit_depth"]
    info["compression"] = "none"
    info["values"] = VALUES_NOTE
    return info


def saturation_level(path) -> float:
    """Automatic saturation level in our units: WhiteLevel - BlackLevel."""
    info = cine_info(path)
    return float(info["white_level"] - info["black_level"])


def _selection(info: dict, frames: FrameRange | None) -> range:
    n = info["image_count"]
    return frames.indices(n) if frames is not None else range(n)


def image_numbers(path, frames: FrameRange | None) -> np.ndarray:
    """Camera image numbers (relative to the trigger) of the selected frames."""
    info = cine_info(path)
    return info["first_image_no"] + np.asarray(_selection(info, frames), dtype=np.int64)


def _guard(info: dict, idx: range, frames: FrameRange | None, flag: str) -> None:
    size = len(idx) * info["height"] * info["width"] * 4
    if size > MAX_BYTES:
        flag = frames.flag if frames is not None else flag
        gui = GUI_FIELD.get(flag)
        raise ValueError(
            f"{len(idx)} frames of {info['height']}x{info['width']} need {size / 1e9:.1f} GB as float32 "
            f"(limit {MAX_BYTES / 1024**3:.0f} GB); select fewer frames with {flag} start:stop[:step]"
            + (f" (GUI: the {gui} field)" if gui else ""))


def load_cine(path, frames: FrameRange | None = None, flag: str = "--frames") -> tuple[np.ndarray, int]:
    """(selected frames as float32 raw counts - BlackLevel, (n, H, W); number of stored images).

    Reads only the selected frames. ``flag`` names the frame option in the
    memory-guard message when ``frames`` is None.
    """
    path = Path(path)
    h = _header(path)
    _check(path, h)
    idx = _selection(h, frames)
    _guard(h, idx, frames, flag)
    H, W, black = h["height"], h["width"], float(h["black_level"])
    nbytes = H * W * 2
    out = np.empty((len(idx), H, W), np.float32)
    try:
        with open(path, "rb") as f:
            for k, i in enumerate(idx):
                off = int(h["_offsets"][i])
                f.seek(off)
                head = f.read(4)
                if len(head) != 4:
                    raise _bad(path, f"image {i} is outside the file (truncated file?)")
                ann = struct.unpack("<I", head)[0]
                if ann < 8 or off + ann + nbytes > h["_size"]:
                    raise _bad(path, f"image {i} is incomplete (truncated file?)")
                f.seek(off + ann - 4)
                isize = struct.unpack("<I", f.read(4))[0]
                if isize != nbytes:
                    raise _bad(path, f"image {i} has {isize} bytes, expected {nbytes} for {W}x{H} 16-bit")
                data = f.read(nbytes)
                if len(data) != nbytes:
                    raise _bad(path, f"image {i} is incomplete (truncated file?)")
                a = np.frombuffer(data, dtype="<u2").reshape(H, W)
                out[k] = a[::-1]  # stored bottom-up: flip upright
                out[k] -= black
    except ValueError:
        raise
    except (struct.error, IndexError) as e:
        raise _bad(path, f"{type(e).__name__}: {e}") from None
    return out, h["image_count"]
