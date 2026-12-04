import h5py
import numpy as np
import pytest
import scipy.io
import tifffile
from PIL import Image

from sprayod.io.formats import load_array


def _arr():
    return np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize("ext", [".npy", ".npz", ".tif", ".mat"])
def test_load_array_roundtrip(tmp_path, ext):
    a = _arr()
    p = tmp_path / f"x{ext}"
    key = None
    if ext == ".npy":
        np.save(p, a)
    elif ext == ".npz":
        np.savez(p, a=a, b=a * 2); key = "a"
    elif ext == ".tif":
        tifffile.imwrite(p, a, photometric="minisblack")
    else:
        scipy.io.savemat(p, {"a": a, "b": a * 2}); key = "a"
    out = load_array(p, key=key)
    assert out.dtype == np.float32 and out.shape == (2, 3, 4)
    np.testing.assert_array_equal(out, a)


def test_load_array_mat_v73_axis_order(tmp_path):
    # MATLAB v7.3 (HDF5) stores column-major, so h5py sees axes reversed:
    # a MATLAB (2,3,4) array appears as a (4,3,2) dataset. load_array reverses them.
    a = _arr()
    p = tmp_path / "v73.mat"
    with h5py.File(p, "w") as f:
        f.create_dataset("a", data=a.T)
        f.create_dataset("b", data=a.T * 2)
        f.create_dataset("#refs#/x", data=np.zeros(1))
    np.testing.assert_array_equal(load_array(p, key="a"), a)
    with pytest.raises(ValueError, match="a"):
        load_array(p)


def test_load_array_png_folder(tmp_path):
    d = tmp_path / "pngs"; d.mkdir()
    frames = [np.full((5, 6), 10 * (i + 1), dtype=np.uint8) for i in range(3)]
    for name, f in zip(["b_2.png", "a_1.png", "c_3.png"], [frames[1], frames[0], frames[2]]):
        Image.fromarray(f).save(d / name)
    out = load_array(d)
    assert out.shape == (3, 5, 6) and out.dtype == np.float32
    np.testing.assert_array_equal(out, np.stack(frames).astype(np.float32))


def test_load_array_missing_key_lists_keys(tmp_path):
    np.savez(tmp_path / "a.npz", plvf=np.ones(2), other=np.ones(2))
    with pytest.raises(ValueError, match="plvf"):
        load_array(tmp_path / "a.npz")


def test_load_array_bad_key_and_ext(tmp_path):
    np.savez(tmp_path / "a.npz", plvf=np.ones(2), other=np.ones(2))
    with pytest.raises(ValueError, match="other"):
        load_array(tmp_path / "a.npz", key="nope")
    (tmp_path / "x.xyz").write_text("hi")
    with pytest.raises(ValueError, match="xyz"):
        load_array(tmp_path / "x.xyz")


def test_png_folder_natural_sort(tmp_path):
    from sprayod.io.formats import png_folder_files

    d = tmp_path / "pngs"; d.mkdir()
    names = ["f_10.png", "f_2.png", "f_1.png", "f_100.png"]
    for name in names:
        Image.fromarray(np.full((2, 2), int(name[2:-4]), dtype=np.uint8)).save(d / name)
    assert [p.name for p in png_folder_files(d)] == ["f_1.png", "f_2.png", "f_10.png", "f_100.png"]
    out = load_array(d)
    assert out[:, 0, 0].tolist() == [1, 2, 10, 100]


def test_png_folder_rejects_palette(tmp_path):
    d = tmp_path / "pngs"; d.mkdir()
    Image.fromarray(np.zeros((2, 2), np.uint8)).convert("P").save(d / "a.png")
    with Image.open(d / "a.png") as im:
        assert im.mode == "P"
    with pytest.raises(ValueError, match="palette"):
        load_array(d)
