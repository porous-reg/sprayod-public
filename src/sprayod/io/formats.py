"""Array file loaders (all return float32)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .frames import FrameRange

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


# image-folder types; .tif/.tiff and .jpg/.jpeg count as one type each
FOLDER_TYPES = {".png": "png", ".tif": "tif", ".tiff": "tif", ".bmp": "bmp", ".jpg": "jpg", ".jpeg": "jpg"}
JPEG_WARNING = "JPEG is lossy; intensities are changed; OD is biased"


def _folder_groups(path: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for f in Path(path).iterdir():
        kind = FOLDER_TYPES.get(f.suffix.lower())
        if kind is not None and f.is_file():
            groups.setdefault(kind, []).append(f)
    return groups


def image_folder_kind(path: Path) -> str:
    """'png', 'tif', 'bmp' or 'jpg': the one image type in the folder (ValueError when mixed or empty)."""
    groups = _folder_groups(path)
    if not groups:
        raise ValueError(f"{path}: no image files found (.png, .tif/.tiff, .bmp, .jpg/.jpeg)")
    if len(groups) > 1:
        exts = sorted({f.suffix.lower() for files in groups.values() for f in files})
        raise ValueError(f"{path}: the folder mixes image types {', '.join(exts)}; "
                         "keep one type per folder (each file is one frame)")
    return next(iter(groups))


def image_folder_files(path: Path) -> list[Path]:
    """The image files in ``path`` (one type) in natural order (f_2 before f_10)."""
    kind = image_folder_kind(path)
    return sorted(_folder_groups(path)[kind], key=lambda f: _natural_key(f.name))


png_folder_files = image_folder_files  # older name


def file_list_summary(files: list[Path]) -> dict:
    """count, first and last file name; all names too when there are not many."""
    names = [f.name for f in files]
    out = {"count": len(names), "first": names[0] if names else None, "last": names[-1] if names else None}
    if len(names) <= _NAMES_LISTED_MAX:
        out["names"] = names
    return out


_GRAY_MODES = ("L", "I", "F", "I;16", "I;16B", "I;16L", "I;16N")


def _read_image(f: Path) -> np.ndarray:
    """One grayscale frame (2-D), keeping 16-bit values."""
    if f.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        a = tifffile.imread(f)
    else:
        from PIL import Image

        with Image.open(f) as im:
            if im.mode in ("P", "PA"):
                raise ValueError(
                    f"{f.name}: palette (mode {im.mode}) image holds color-table indices, not intensities; "
                    "save the frames as grayscale")
            if im.mode not in _GRAY_MODES:
                raise ValueError(f"{f.name}: colour image (mode {im.mode}); save the frames as grayscale "
                                 "(one channel, 8 or 16 bit)")
            a = np.asarray(im)
    if a.ndim != 2:
        raise ValueError(f"{f.name}: each file must hold one 2-D grayscale frame, got shape {a.shape}")
    return a


def _load_image_folder(path: Path, frames: FrameRange | None) -> tuple[np.ndarray, int]:
    files = image_folder_files(path)
    idx = frames.indices(len(files)) if frames is not None else range(len(files))
    out = None
    for k, i in enumerate(idx):
        a = _read_image(files[i])
        if out is None:
            out = np.empty((len(idx), *a.shape), np.float32)
        elif a.shape != out.shape[1:]:
            raise ValueError(f"{path}: frames have different shapes ({files[i].name} is {a.shape}, "
                             f"{files[idx[0]].name} is {out.shape[1:]})")
        out[k] = a
    return out, len(files)


def _select(a: np.ndarray, frames: FrameRange | None, path: Path) -> tuple[np.ndarray, int]:
    if a.ndim != 3:
        if frames is not None:
            raise ValueError(f"{frames.flag} needs a 3-D stack (frames, H, W); {path.name} has shape {a.shape}")
        return np.asarray(a, dtype=np.float32), 1
    n = a.shape[0]
    if frames is None:
        return np.asarray(a, dtype=np.float32), n
    idx = frames.indices(n)
    return np.asarray(a[idx.start:idx.stop:idx.step], dtype=np.float32), n


def load_stack(path: Path, key: str | None = None, frames: FrameRange | None = None,
               flag: str = "--frames") -> tuple[np.ndarray, int]:
    """(float32 array of the selected frames, number of frames in the file).

    See load_array. A .cine file and an image folder read only the selected
    frames; other files are loaded, then sliced. A 2-D image counts as 1 frame
    (``frames`` then is an error). ``flag`` names the frame option in the
    .cine memory-guard message when ``frames`` is None.
    """
    path = Path(path)
    if path.is_dir():
        return _load_image_folder(path, frames)
    ext = path.suffix.lower()
    if ext == ".cine":
        from .cine import load_cine

        return load_cine(path, frames, flag)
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
    return _select(np.asarray(a), frames, path)


def load_array(path: Path, key: str | None = None, frames: FrameRange | None = None) -> np.ndarray:
    """Load an array as float32.

    Supported: .npy; .npz (key); .tif/.tiff stacks; .mat v5 (scipy) and v7.3
    (h5py; axes reversed to MATLAB order); Phantom .cine (16-bit
    uncompressed monochrome; values = raw counts - BlackLevel, not clipped); a folder of grayscale .png, .tif/.tiff, .bmp or .jpg/.jpeg
    (one type per folder, one frame per file, natural name order: f_2 before
    f_10) -> (n, H, W); palette and colour images are refused. If ``key`` is
    missing for npz/mat, a ValueError lists the available keys (a
    single-variable file needs no key). ``frames`` selects stack frames
    (0-based, stop exclusive); cine files and folders read only those frames.
    """
    return load_stack(path, key, frames)[0]
