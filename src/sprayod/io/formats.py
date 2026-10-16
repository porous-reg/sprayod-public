"""Array file loaders (all return float32)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_NAMES_LISTED_MAX = 50  # file_list_summary lists every name up to this count


def _pick(keys: list[str], key: str | None, path: Path) -> str:
    keys = sorted(keys)
    if key is None:
        if len(keys) == 1:
            return keys[0]
        raise ValueError(f"{path.name}: key is required; available keys: {keys}")
    if key not in keys:
        raise ValueError(f"{path.name}: key {key!r} not found; available keys: {keys}")
    return key


def _stack_cells(frames: list[np.ndarray], path: Path, name: str) -> np.ndarray:
    """Stack the frames of a MATLAB cell array (in MATLAB linear order) into (n, ...)."""
    shapes = {np.shape(f) for f in frames}
    if len(shapes) != 1:
        raise ValueError(f"{path.name}: cell array {name!r} holds frames of different shapes {sorted(shapes)}")
    return np.stack([np.asarray(f, dtype=np.float32) for f in frames])


def _load_mat(path: Path, key: str | None) -> np.ndarray:
    import h5py

    if h5py.is_hdf5(path):
        # MATLAB v7.3 (HDF5) is column-major, so h5py reports the axes reversed:
        # a MATLAB (2,3,4) array is a (4,3,2) dataset. We reverse the axes
        # (full transpose) so the result has the same shape MATLAB shows.
        with h5py.File(path, "r") as f:
            names = [k for k, v in f.items() if isinstance(v, h5py.Dataset)]
            k = _pick(names, key, path)
            ds = f[k]
            if ds.dtype == h5py.ref_dtype:  # cell array: references to one frame each
                refs = np.asarray(ds).T.ravel(order="F")  # MATLAB linear order
                return _stack_cells([np.asarray(f[r]).T for r in refs], path, k)
            data = np.asarray(ds)
        return np.ascontiguousarray(data.T)
    import scipy.io

    m = scipy.io.loadmat(path)  # v5: already in MATLAB axis order
    names = [k for k in m if not k.startswith("__")]
    k = _pick(names, key, path)
    a = np.asarray(m[k])
    if a.dtype == object:  # cell array, e.g. a 1x400 cell of 512x512 frames
        return _stack_cells(list(a.ravel(order="F")), path, k)
    return a


def _natural_key(name: str) -> tuple:
    """Sort key that compares the digit runs as integers: f_2 < f_10."""
    parts = re.split(r"(\d+)", name.lower())
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts)), name


def png_folder_files(path: Path) -> list[Path]:
    """The .png files in ``path`` in natural order (f_2.png before f_10.png)."""
    return sorted(Path(path).glob("*.png"), key=lambda f: _natural_key(f.name))


def file_list_summary(files: list[Path]) -> dict:
    """count, first and last file name; all names too when there are not many."""
    names = [f.name for f in files]
    out = {"count": len(names), "first": names[0] if names else None, "last": names[-1] if names else None}
    if len(names) <= _NAMES_LISTED_MAX:
        out["names"] = names
    return out


def _load_png_folder(path: Path) -> np.ndarray:
    from PIL import Image

    files = png_folder_files(path)
    if not files:
        raise ValueError(f"{path}: no .png files found")
    frames = []
    for f in files:
        with Image.open(f) as im:
            if im.mode in ("P", "PA"):
                raise ValueError(
                    f"{f.name}: palette (mode {im.mode}) PNG holds color-table indices, not intensities; "
                    "save the frames as grayscale PNG"
                )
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
    (h5py; axes reversed to MATLAB order); a folder of grayscale .png in
    natural name order (f_2 before f_10) -> (n, H, W); palette PNGs are
    refused. If ``key`` is missing for npz/mat, a ValueError lists the
    available keys (a single-variable file needs no key).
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
