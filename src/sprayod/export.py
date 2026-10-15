"""Write correction results (arrays, metadata, previews) to a directory."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from .engine import CorrectionResult

_COLOR_MAX = 8.0  # fixed display scale for the GIF / preview (display only)
_FORMATS = ("npz", "tif", "mat")
# Every file name save_result can write. A re-run into the same folder removes
# the ones that are not part of the new set, so the folder is never a mix of runs.
KNOWN_OUTPUTS = frozenset(
    [f"{stem}.{ext}" for stem in ("tau_true", "flags", "plvf_true") for ext in _FORMATS]
    + ["metadata.json", "preview.png", "preview.gif"]
)


def _write_array(path: Path, name: str, arr: np.ndarray, fmt: str) -> None:
    if fmt == "npz":
        with open(path, "wb") as fh:
            np.savez(fh, **{name: arr})
    elif fmt == "tif":
        import tifffile

        tifffile.imwrite(path, arr)
    elif fmt == "mat":
        from scipy.io import savemat

        savemat(path, {name: arr})
    else:
        raise ValueError(f"unknown format {fmt!r}")


def _preview_png(path: Path, tau_true: np.ndarray, tau_meas: np.ndarray | None) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # non-interactive Agg
    from matplotlib.figure import Figure

    note = "display only - use the saved arrays for quantitative work"
    if tau_true.ndim == 3:
        score = tau_meas if tau_meas is not None else tau_true
        means = np.array([np.nanmean(f) if np.isfinite(f).any() else -np.inf for f in score])
        k = int(np.argmax(means))
        panels = [("corrected", tau_true[k])]
        if tau_meas is not None:
            panels.insert(0, ("measured", np.asarray(tau_meas)[k]))
        fig = Figure(figsize=(5.0 * len(panels), 4.6))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, len(panels), squeeze=False)[0]
        for ax, (title, img) in zip(axes, panels):
            im = ax.imshow(img, vmin=0, vmax=_COLOR_MAX, cmap="viridis")
            ax.set_title(f"{title} tau (frame {k})")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, label="tau")
    else:  # ROI mode: one value per frame
        fig = Figure(figsize=(5.5, 4.2))
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        if tau_meas is not None:
            ax.plot(np.asarray(tau_meas), "o-", label="measured")
        ax.plot(tau_true, "s-", label="corrected")
        ax.set_xlabel("frame")
        ax.set_ylabel("tau")
        ax.legend()
    fig.suptitle(note, fontsize=9)
    fig.savefig(path, dpi=120, format="png")


def _preview_gif(path: Path, tau_true: np.ndarray) -> None:
    import imageio.v2 as imageio
    from matplotlib import colormaps

    cmap = colormaps["viridis"]
    frames = []
    for f in tau_true:
        rgba = cmap(np.clip(np.nan_to_num(f, nan=0.0) / _COLOR_MAX, 0, 1))
        rgb = (rgba[..., :3] * 255).astype(np.uint8)
        rgb[~np.isfinite(f)] = 0
        frames.append(rgb)
    imageio.mimsave(path, frames, format="GIF", duration=0.1)


def save_result(
    out_dir: Path,
    result: CorrectionResult,
    metadata: dict,
    fmt: Literal["npz", "tif", "mat"] = "npz",
    plvf_true: np.ndarray | None = None,
    tau_meas: np.ndarray | None = None,
) -> tuple[list[Path], list[str]]:
    """Write tau_true, flags, [plvf_true], metadata.json, preview.png, [preview.gif].

    Everything is written to temp names first and moved into place at the end,
    so a failure never leaves a half-written result set. After the move, known
    output files from an earlier run (KNOWN_OUTPUTS) that are not part of this
    set are deleted (every delete is tried; names that
    could not be removed are returned as the second item instead of raising); other files in ``out_dir`` are not touched. ``tau_meas`` (optional)
    adds the measured panel to preview.png. The GIF is only made for pixel
    (3-D) results; ROI-mode results (1-D) get a line-plot preview.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    jobs: list[tuple[str, Callable[[Path], None]]] = [
        (f"tau_true.{fmt}", lambda p: _write_array(p, "tau_true", result.tau_true, fmt)),
        (f"flags.{fmt}", lambda p: _write_array(p, "flags", result.flags, fmt)),
    ]
    if plvf_true is not None:
        jobs.append((f"plvf_true.{fmt}", lambda p: _write_array(p, "plvf_true", plvf_true, fmt)))
    jobs.append(("metadata.json", lambda p: p.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")))
    jobs.append(("preview.png", lambda p: _preview_png(p, result.tau_true, tau_meas)))
    if result.tau_true.ndim == 3:
        jobs.append(("preview.gif", lambda p: _preview_gif(p, result.tau_true)))

    staged: list[tuple[Path, Path]] = []
    try:
        for name, write in jobs:
            tmp = out_dir / f".tmp-{tag}-{name}"
            staged.append((tmp, out_dir / name))
            write(tmp)
        for tmp, final in staged:
            os.replace(tmp, final)
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    written = {final.name for _, final in staged}
    not_deleted: list[str] = []
    for name in sorted(KNOWN_OUTPUTS - written):
        try:
            (out_dir / name).unlink(missing_ok=True)
        except OSError:
            not_deleted.append(name)
    return [final for _, final in staged], not_deleted
