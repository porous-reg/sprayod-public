"""Frame ranges and image-folder input (png, tif, bmp, jpg)."""
import numpy as np
import pytest
from PIL import Image

from sprayod.io.formats import (
    FrameRange, image_folder_files, image_folder_kind, load_array, load_stack,
)


# ---------- FrameRange ----------
@pytest.mark.parametrize("text,n,want", [
    ("0:5", 10, [0, 1, 2, 3, 4]),
    ("2:9:3", 10, [2, 5, 8]),
    ("5:", 7, [5, 6]),
    (":3", 10, [0, 1, 2]),
    ("8:100", 10, [8, 9]),  # Python slice rules: stop is clipped to the frame count
    (" 1 : 3 ", 10, [1, 2]),
])
def test_frame_range_valid(text, n, want):
    fr = FrameRange.parse(text)
    assert list(fr.indices(n)) == want


@pytest.mark.parametrize("text", ["", "5", "a:b", "-1:5", "0:-2", "0:5:0", "0:5:-1", "3:3", "5:2", "1:2:3:4", "0.5:2"])
def test_frame_range_invalid(text):
    with pytest.raises(ValueError, match="--frames"):
        FrameRange.parse(text)


def test_frame_range_names_the_option_and_empty_selection():
    with pytest.raises(ValueError, match="--i0-frames"):
        FrameRange.parse("x", "--i0-frames")
    with pytest.raises(ValueError, match="10 frames"):
        FrameRange.parse("20:30").indices(10)


def test_frame_range_str_roundtrip():
    assert str(FrameRange.parse("2:9:3")) == "2:9:3"
    assert str(FrameRange.parse("5:")) == "5:"


# ---------- frames on stacks ----------
def test_frames_applied_to_npz_stack(tmp_path):
    a = np.arange(6 * 2 * 3, dtype=np.uint16).reshape(6, 2, 3)
    np.savez(tmp_path / "a.npz", x=a)
    out, total = load_stack(tmp_path / "a.npz", "x", FrameRange.parse("1:6:2"))
    assert total == 6 and out.dtype == np.float32
    np.testing.assert_array_equal(out, a[1:6:2].astype(np.float32))
    np.testing.assert_array_equal(load_array(tmp_path / "a.npz", "x", FrameRange.parse("0:1")), a[:1])


def test_frames_on_a_2d_image_is_an_error(tmp_path):
    np.save(tmp_path / "a.npy", np.ones((4, 4), np.float32))
    with pytest.raises(ValueError, match="3-D"):
        load_array(tmp_path / "a.npy", frames=FrameRange.parse("0:1"))


# ---------- image folders ----------
def _folder(tmp_path, name="d"):
    d = tmp_path / name
    d.mkdir()
    return d


def test_tif_folder_keeps_16_bit(tmp_path):
    import tifffile

    d = _folder(tmp_path)
    frames = [np.full((4, 5), v, np.uint16) for v in (1000, 40000, 65535)]
    for i, f in enumerate(frames):
        tifffile.imwrite(d / f"img_{i + 1}.tif", f)
    out = load_array(d)
    assert out.shape == (3, 4, 5) and out.dtype == np.float32
    assert out[:, 0, 0].tolist() == [1000, 40000, 65535]
    assert image_folder_kind(d) == "tif"


def test_tiff_and_tif_count_as_one_type(tmp_path):
    import tifffile

    d = _folder(tmp_path)
    tifffile.imwrite(d / "a_1.tif", np.ones((2, 2), np.uint16))
    tifffile.imwrite(d / "a_2.TIFF", np.ones((2, 2), np.uint16) * 2)
    assert load_array(d)[:, 0, 0].tolist() == [1, 2]


def test_bmp_folder(tmp_path):
    d = _folder(tmp_path)
    for i in range(3):
        Image.fromarray(np.full((3, 4), 10 * (i + 1), np.uint8)).save(d / f"f{i}.bmp")
    out = load_array(d)
    assert out.shape == (3, 3, 4) and out[:, 0, 0].tolist() == [10, 20, 30]
    assert image_folder_kind(d) == "bmp"


def test_jpg_folder_loads(tmp_path):
    d = _folder(tmp_path)
    for i in range(2):
        Image.fromarray(np.full((8, 8), 100, np.uint8)).save(d / f"f{i}.jpg", quality=95)
    out = load_array(d)
    assert out.shape == (2, 8, 8)
    assert abs(float(out.mean()) - 100) < 3
    assert image_folder_kind(d) == "jpg"


def test_mixed_extensions_error_lists_them(tmp_path):
    d = _folder(tmp_path)
    Image.fromarray(np.zeros((2, 2), np.uint8)).save(d / "a.png")
    Image.fromarray(np.zeros((2, 2), np.uint8)).save(d / "b.bmp")
    (d / "notes.txt").write_text("ignored")
    with pytest.raises(ValueError, match=r"\.bmp.*\.png"):
        load_array(d)


def test_rgb_refused(tmp_path):
    d = _folder(tmp_path)
    Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(d / "a.bmp")
    with pytest.raises(ValueError, match="grayscale"):
        load_array(d)


def test_rgb_tif_refused(tmp_path):
    import tifffile

    d = _folder(tmp_path)
    tifffile.imwrite(d / "a.tif", np.zeros((4, 4, 3), np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="2-D"):
        load_array(d)


def test_folder_frames_read_only_selected_files(tmp_path, monkeypatch):
    d = _folder(tmp_path)
    for i in range(10):
        Image.fromarray(np.full((2, 2), i, np.uint8)).save(d / f"f_{i}.png")
    opened = []
    real_open = Image.open
    monkeypatch.setattr(Image, "open", lambda p, *a, **k: (opened.append(p.name), real_open(p, *a, **k))[1])
    out, total = load_stack(d, None, FrameRange.parse("2:8:3"))
    assert total == 10 and out[:, 0, 0].tolist() == [2, 5]
    assert opened == ["f_2.png", "f_5.png"]
    assert [f.name for f in image_folder_files(d)][:3] == ["f_0.png", "f_1.png", "f_2.png"]


def test_empty_folder_message(tmp_path):
    d = _folder(tmp_path)
    with pytest.raises(ValueError, match="no image files"):
        load_array(d)
