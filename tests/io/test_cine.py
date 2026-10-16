"""Phantom .cine reading: unit tests with pycine replaced by a fake, plus one test on a real file."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sprayod.io import cine
from sprayod.io.formats import FrameRange, load_array, load_stack

REAL = Path(r"B:\Research\ML_Data\alkylate\G2\primary\shot1.cine")


class FakeCine:
    """Stands in for pycine.file.read_header and pycine.raw.read_frames.

    Stored image k (0-based) is filled with the value k; ``reads`` records
    every (0-based first image, count) that was asked for.
    """

    def __init__(self, n=50, h=6, w=4, first=-20, rate=25000.0, bits=16, compression=0, cfa=0, color=0):
        self.n, self.h, self.w = n, h, w
        self.header = {
            "cinefileheader": SimpleNamespace(ImageCount=n, FirstImageNo=first),
            "bitmapinfoheader": SimpleNamespace(biWidth=w, biHeight=h, biBitCount=bits, biCompression=compression),
            "setup": SimpleNamespace(FrameRate=rate, RealBPP=12, CFA=cfa, bEnableColor=color),
        }
        self.reads: list[tuple[int, int]] = []

    def read_header(self, path):
        return self.header

    def read_frames(self, path, start_frame=False, start_frame_cine=False, count=None):
        first = max(int(start_frame) - 1, 0)  # pycine: start_frame is 1-based (0 also means the first)
        count = count or self.n - first
        self.reads.append((first, count))

        def gen():
            for k in range(first, min(first + count, self.n)):
                yield np.full((self.h, self.w), k, np.uint16)

        return gen(), self.header["setup"], 12


@pytest.fixture
def fake(monkeypatch, tmp_path):
    import pycine.file
    import pycine.raw

    f = FakeCine()
    monkeypatch.setattr(pycine.file, "read_header", f.read_header)
    monkeypatch.setattr(pycine.raw, "read_frames", f.read_frames)
    f.path = tmp_path / "shot.cine"
    f.path.write_bytes(b"")
    return f


def test_cine_info(fake):
    info = cine.cine_info(fake.path)
    assert info == {"image_count": 50, "first_image_no": -20, "width": 4, "height": 6, "bit_depth": 12,
                    "frame_rate_hz": 25000.0, "compression": "none"}


def test_cine_reads_only_the_selected_frames(fake):
    out, total = load_stack(fake.path, None, FrameRange.parse("10:15"))
    assert total == 50 and out.shape == (5, 6, 4) and out.dtype == np.float32
    assert out[:, 0, 0].tolist() == [10, 11, 12, 13, 14]
    assert sum(c for _, c in fake.reads) == 5


def test_cine_step(fake):
    out = load_array(fake.path, frames=FrameRange.parse("3:40:12"))
    assert out[:, 0, 0].tolist() == [3, 15, 27, 39]
    assert sum(c for _, c in fake.reads) <= 40  # never the whole file


def test_cine_all_frames_by_default(fake):
    out = load_array(fake.path)
    assert out.shape == (50, 6, 4) and out[-1, 0, 0] == 49


def test_cine_memory_guard(fake, monkeypatch):
    monkeypatch.setattr(cine, "MAX_BYTES", 10 * 6 * 4 * 4)  # room for 10 frames
    load_array(fake.path, frames=FrameRange.parse("0:10"))
    fake.reads.clear()
    with pytest.raises(ValueError, match=r"11 frames.*--frames"):
        load_array(fake.path, frames=FrameRange.parse("0:11"))
    assert fake.reads == []  # refused before reading


def test_cine_default_guard_is_4_gb():
    assert cine.MAX_BYTES == 4 * 1024**3


@pytest.mark.parametrize("change,word", [
    ({"compression": 1}, "compressed"), ({"cfa": 3}, "colour"), ({"color": 1}, "colour"), ({"bits": 24}, "colour"),
    ({"bits": 8}, "16-bit"),
])
def test_cine_rejects_unsupported(monkeypatch, tmp_path, change, word):
    import pycine.file
    import pycine.raw

    f = FakeCine(**change)
    monkeypatch.setattr(pycine.file, "read_header", f.read_header)
    monkeypatch.setattr(pycine.raw, "read_frames", f.read_frames)
    p = tmp_path / "x.cine"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match=word):
        load_array(p, frames=FrameRange.parse("0:2"))


def test_cine_image_numbers(fake):
    assert cine.image_numbers(fake.path, FrameRange.parse("0:3")).tolist() == [-20, -19, -18]
    assert cine.image_numbers(fake.path, None).size == 50


@pytest.mark.skipif(not REAL.exists(), reason="real .cine file not available")
def test_real_cine_frames_0_5():
    info = cine.cine_info(REAL)
    assert info["image_count"] == 14881 and info["bit_depth"] == 12
    a = load_array(REAL, frames=FrameRange.parse("0:5"))
    assert a.shape == (5, 304, 304) and a.dtype == np.float32
    assert float(a.max()) <= 4095
