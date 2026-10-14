"""Array file loaders (all return float32)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _pick(keys: list[str], key: str | None, path: Path) -> str:
    keys = sorted(keys)
    if key is None:
        if len(keys) == 1:
            return keys[0]
        raise ValueError(f"{path.name}: key is required; available keys: {keys}")
    if key not in keys:
        raise ValueError(f"{path.name}: key {key!r} not found; available keys: {keys}")
    return key


def _load_mat(path: Path, key: str | None) -> np.ndarray:
    import h5py

    if h5py.is_hdf5(path):
        # MATLAB v7.3 (HDF5) is column-major, so h5py reports the axes reversed:
        # a MATLAB (2,3,4) array is a (4,3,2) dataset. We reverse the axes
        # (full transpose) so the result has the same shape MATLAB shows.
        with h5py.File(path, "r") as f:
            names = [k for k, v in f.items() if isinstance(v, h5py.Dataset)]
            k = _pick(names, key, path)
            data = np.asarray(f[k])
        return np.ascontiguousarray(data.T)
    import scipy.io

    m = scipy.io.loadmat(path)  # v5: already in MATLAB axis order
    names = [k for k in m if not k.startswith("__")]
    return np.asarray(m[_pick(names, key, path)])


def _load_png_folder(path: Path) -> np.ndarray:
    from PIL import Image

    files = sorted(path.glob("*.png"))
    if not files:
        raise ValueError(f"{path}: no .png files found")
    frames = []
    for f in files:
        with Image.open(f) as im:
            a = np.asarray(im)
        if a.ndim != 2:
            raise ValueError(f"{f.name}: expected grayscale PNG, got shape {a.shape}")
        frames.append(a)
    if len({a.shape for a in frames}) != 1:
        raise ValueError(f"{path}: PNG frames have different shapes")
    return np.stack(frames)


def load_array(path: Path, key: str | None = None) -> np.ndarray:
    """Load an array as float32.

    Supported: .npy; .npz (key); .tif/.tiff stacks; .mat v5 (scipy) and v7.3
    (h5py; axes reversed to MATLAB order); a folder of .png sorted by name
    (grayscale -> (n, H, W)). If ``key`` is missing for npz/mat, a ValueError
    lists the available keys (a single-variable file needs no key).
    """
    path = Path(path)
    if path.is_dir():
        return _load_png_folder(path).astype(np.float32)
    ext = path.suffix.lower()
    if ext == ".npy":
        a = np.load(path, allow_pickle=False)
    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            a = z[_pick(list(z.files), key, path)]
    elif ext in (".tif", ".tiff"):
        import tifffile

        a = tifffile.imread(path)
    elif ext == ".mat":
        a = _load_mat(path, key)
    else:
        raise ValueError(f"unsupported file type {ext!r} for {path.name}")
    return np.asarray(a, dtype=np.float32)
