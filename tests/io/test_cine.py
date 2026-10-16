"""Phantom .cine reading: small cine files written by the test, plus one test on a real file."""
import ctypes
import struct
from pathlib import Path

import numpy as np
import pytest

from sprayod.io import cine
from sprayod.io.formats import FrameRange, load_array, load_stack

REAL = Path(r"B:\Research\ML_Data\alkylate\G2\primary\shot1.cine")
BLACK, WHITE = 64, 4064


def write_cine(path, frames, first=-20, rate=25000.0, bits=16, compression=0, cfa=0, black=BLACK, white=WHITE,
               image_count=None):
    """Write a minimal uncompressed cine: header, bitmap header, setup, offset table, images.

    ``frames`` is (n, H, W) raw counts (upright); images are stored bottom-up
    like a Phantom camera, each with an 8-byte annotation block.
    """
    from pycine import cine as pc

    frames = np.asarray(frames, dtype=np.uint16)
    n, h, w = frames.shape
    cfh, bih, setup = pc.CINEFILEHEADER(), pc.BITMAPINFOHEADER(), pc.SETUP()
    off_setup = ctypes.sizeof(cfh) + ctypes.sizeof(bih)
    off_table = off_setup + ctypes.sizeof(setup)
    first_image = off_table + 8 * n
    cfh.Type, cfh.Headersize, cfh.Version = 0x4943, ctypes.sizeof(cfh), 1
    cfh.FirstImageNo, cfh.ImageCount, cfh.TotalImageCount = first, n if image_count is None else image_count, n
    cfh.OffImageHeader, cfh.OffSetup, cfh.OffImageOffsets = ctypes.sizeof(cfh), off_setup, off_table
    bih.biSize, bih.biWidth, bih.biHeight, bih.biPlanes = ctypes.sizeof(bih), w, h, 1
    bih.biBitCount, bih.biCompression, bih.biSizeImage = bits, compression, w * h * 2
    setup.FrameRate, setup.RealBPP, setup.BlackLevel, setup.WhiteLevel, setup.CFA = int(rate), 12, black, white, cfa
    block = 8 + w * h * 2
    offsets = [first_image + k * block for k in range(n)]
    with open(path, "wb") as f:
        f.write(bytes(cfh) + bytes(bih) + bytes(setup) + struct.pack(f"<{n}q", *offsets))
        for a in frames:
            f.write(struct.pack("<II", 8, w * h * 2) + np.ascontiguousarray(a[::-1]).astype("<u2").tobytes())
    return Path(path)


def _stack(n=50, h=6, w=4):
    """Stored image k is filled with raw count 100 + k; pixel (0, 0) of every image is 40 (below black)."""
    a = np.stack([np.full((h, w), 100 + k, np.uint16) for k in range(n)])
    a[:, 0, 0] = 40
    a[:, -1, 1] = 7  # marks the bottom row: checks the orientation
    return a


@pytest.fixture
def shot(tmp_path):
    cine._header_cached.cache_clear()
    return write_cine(tmp_path / "shot.cine", _stack())


def test_cine_info(shot):
    info = cine.cine_info(shot)
    want = {"image_count": 50, "first_image_no": -20, "width": 4, "height": 6, "bit_depth": 12, "real_bpp": 12,
            "frame_rate_hz": 25000.0, "black_level": 64, "white_level": 4064, "compression": "none"}
    assert {k: info[k] for k in want} == want
    assert "BlackLevel" in info["values"]
    assert cine.saturation_level(shot) == 4000.0


def test_values_are_raw_minus_black_without_clipping(shot):
    a = load_array(shot, frames=FrameRange.parse("0:2"))
    assert a.dtype == np.float32
    assert a[0, 1, 1] == 100 - 64 and a[1, 1, 1] == 101 - 64
    assert a[0, 0, 0] == 40 - 64  # below the black level: negative, not clipped
    assert a[0, -1, 1] == 7 - 64  # upright orientation kept


def test_cine_reads_the_selected_frames(shot):
    out, total = load_stack(shot, None, FrameRange.parse("10:15"))
    assert total == 50 and out.shape == (5, 6, 4)
    assert (out[:, 1, 1] + 64).tolist() == [110, 111, 112, 113, 114]


def test_cine_step_and_all(shot):
    assert (load_array(shot, frames=FrameRange.parse("3:40:12"))[:, 1, 1] + 64).tolist() == [103, 115, 127, 139]
    a = load_array(shot)
    assert a.shape == (50, 6, 4) and a[-1, 1, 1] == 149 - 64


def test_cine_memory_guard(shot, monkeypatch):
    monkeypatch.setattr(cine, "MAX_BYTES", 10 * 6 * 4 * 4)  # room for 10 frames
    load_array(shot, frames=FrameRange.parse("0:10"))
    with pytest.raises(ValueError, match=r"11 frames.*--frames.*GUI: the Frames field"):
        load_array(shot, frames=FrameRange.parse("0:11"))
    with pytest.raises(ValueError, match=r"--i0-frames.*GUI: the I0 frames field"):
        load_array(shot, frames=FrameRange.parse("0:11", "--i0-frames"))
    with pytest.raises(ValueError, match=r"--dark-frames.*Dark frames"):
        load_stack(shot, None, None, flag="--dark-frames")


def test_cine_default_guard_is_4_gb():
    assert cine.MAX_BYTES == 4 * 1024**3


@pytest.mark.parametrize("change,word", [
    ({"compression": 1}, "compressed"), ({"cfa": 3}, "colour"), ({"bits": 24}, "colour"), ({"bits": 8}, "16-bit"),
])
def test_cine_rejects_unsupported(tmp_path, change, word):
    p = write_cine(tmp_path / "x.cine", _stack(3), **change)
    with pytest.raises(ValueError, match=word):
        load_array(p, frames=FrameRange.parse("0:2"))


def test_garbage_file_is_not_a_cine(tmp_path):
    p = tmp_path / "junk.cine"
    p.write_bytes(bytes(range(200)))
    with pytest.raises(ValueError, match="junk.cine: not a readable Phantom cine file"):
        load_array(p)
    p.write_bytes(b"CI" + bytes(198))
    with pytest.raises(ValueError, match="not a readable Phantom cine file"):
        cine.cine_info(p)


def test_zero_images_header(tmp_path):
    p = write_cine(tmp_path / "zero.cine", _stack(3), image_count=0)
    with pytest.raises(ValueError, match="not a readable Phantom cine file.*0 images"):
        load_array(p)


@pytest.mark.parametrize("cut", [10, 60, 2000])
def test_truncated_file(tmp_path, cut):
    p = write_cine(tmp_path / "t.cine", _stack(5))
    data = p.read_bytes()
    p.write_bytes(data[:-cut])
    with pytest.raises(ValueError, match="not a readable Phantom cine file"):
        load_array(p)


def test_cine_image_numbers(shot):
    assert cine.image_numbers(shot, FrameRange.parse("0:3")).tolist() == [-20, -19, -18]
    assert cine.image_numbers(shot, None).size == 50


@pytest.mark.skipif(not REAL.exists(), reason="real .cine file not available")
def test_real_cine_frames_0_5():
    info = cine.cine_info(REAL)
    assert info["image_count"] == 14881 and info["bit_depth"] == 12
    a = load_array(REAL, frames=FrameRange.parse("0:5"))
    assert a.shape == (5, 304, 304) and a.dtype == np.float32
    assert float(a.max()) <= 4095 - info["black_level"] and float(a.min()) < 0  # raw - black, not clipped
