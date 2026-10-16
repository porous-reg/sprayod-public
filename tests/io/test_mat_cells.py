"""MATLAB cell arrays of frames (e.g. PLVF.mat = 1x400 cell of 512x512) load as one (n, H, W) stack."""

import h5py
import numpy as np
import pytest
import scipy.io

from sprayod.io.formats import load_array


def _frames(n=3, h=4, w=5):
    return [np.full((h, w), i + 0.5, dtype=np.float64) + np.arange(w) * 0.01 for i in range(n)]


def test_v5_row_cell_stacks_in_order(tmp_path):
    cell = np.empty((1, 3), dtype=object)
    for i, f in enumerate(_frames()):
        cell[0, i] = f
    scipy.io.savemat(tmp_path / "c.mat", {"PLVF": cell})
    a = load_array(tmp_path / "c.mat")
    assert a.shape == (3, 4, 5) and a.dtype == np.float32
    assert np.allclose(a[:, 0, 0], [0.5, 1.5, 2.5])


def test_v5_column_cell(tmp_path):
    cell = np.empty((3, 1), dtype=object)
    for i, f in enumerate(_frames()):
        cell[i, 0] = f
    scipy.io.savemat(tmp_path / "c.mat", {"PLVF": cell})
    assert np.allclose(load_array(tmp_path / "c.mat")[:, 0, 0], [0.5, 1.5, 2.5])


def test_v5_cell_shape_mismatch_message(tmp_path):
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0] = np.zeros((4, 5))
    cell[0, 1] = np.zeros((4, 6))
    scipy.io.savemat(tmp_path / "c.mat", {"PLVF": cell})
    with pytest.raises(ValueError, match="cell"):
        load_array(tmp_path / "c.mat")


def test_v73_cell_stacks_in_order(tmp_path):
    # MATLAB v7.3 stores a 1x3 cell as a (3, 1) dataset of object references into #refs#;
    # each referenced frame is stored transposed (W, H).
    with h5py.File(tmp_path / "c.mat", "w") as f:
        refs = f.create_group("#refs#")
        ref_ds = f.create_dataset("PLVF", (3, 1), dtype=h5py.ref_dtype)
        for i, fr in enumerate(_frames()):
            d = refs.create_dataset(f"f{i}", data=fr.T)
            ref_ds[i, 0] = d.ref
    a = load_array(tmp_path / "c.mat")
    assert a.shape == (3, 4, 5)
    assert np.allclose(a[:, 0, 0], [0.5, 1.5, 2.5]) and np.allclose(a[0, 0, :], 0.5 + np.arange(5) * 0.01)
