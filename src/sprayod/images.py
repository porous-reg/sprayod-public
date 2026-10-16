"""Viewable image export: one PNG per frame and a GIF of measured | corrected tau (display only)."""
from __future__ import annotations

import math
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

FIXED_LIMITS = (0.0, 8.0)  # the table range of true tau
_AUTO_SAMPLE_MAX = 2_000_000
_VMAX_MIN = 0.1
GIF_FPS_MAX = 50.0  # GIF delays are in 10 ms units; most viewers play delays < 20 ms at 100 ms
IMAGE_DIR = "images"
GIF_NAME = "animation.gif"
_FRAME_RE = re.compile(r"frame_\d+\.png")
CINE_HEADER = "cine header"  # time source: image number / header frame rate (+ time offset)
ROI_MESSAGE = "images need pixel data; ROI mode gives one value per frame"


@dataclass
class ImageOptions:
    png: bool = True
    gif: bool = True
    scale: Literal["fixed", "auto"] = "fixed"
    gif_fps: float = 10.0
    gif_step: int = 1
    frame_rate_hz: float | None = None
    time_offset_ms: float = 0.0
    times_ms: np.ndarray | None = None
    cmap: str = "viridis"
    times_key: str | None = None  # name of the times array (recorded in metadata.json only)
    times_source: str | None = None  # where times_ms came from, e.g. "cine header" (metadata.json)
    times_note: str = ""  # subtitle under the frame time, e.g. "time from camera trigger"
    header_rate_hz: float | None = None  # cine header frame rate behind times_ms (metadata.json only)

    def __post_init__(self) -> None:
        if self.scale not in ("fixed", "auto"):
            raise ValueError(f"image scale must be 'fixed' or 'auto', got {self.scale!r}")
        if not (_finite(self.gif_fps) and 0 < self.gif_fps <= GIF_FPS_MAX):
            raise ValueError(f"GIF fps must be > 0 and at most {GIF_FPS_MAX:g}, got {self.gif_fps}")
        step = self.gif_step
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError(f"GIF step must be a whole number >= 1, got {step!r}")
        self.gif_step = int(step)
        _check_rate(self.frame_rate_hz)
        if not _finite(self.time_offset_ms):
            raise ValueError(f"time offset must be a finite number (ms), got {self.time_offset_ms}")
        if self.times_ms is not None:
            t = np.asarray(self.times_ms, dtype=np.float64)
            if t.ndim != 1 or not np.isfinite(t).all():
                raise ValueError("the times array must be 1-D and finite (ms)")
            self.times_ms = t
            if self.time_offset_ms != 0 and self.times_source != CINE_HEADER:
                raise ValueError("a time offset cannot be used with a times array (the array gives the times)")


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _check_rate(rate) -> None:
    if rate is not None and not (_finite(rate) and rate > 0):
        raise ValueError(f"frame rate must be a finite number > 0 (Hz), got {rate}")


def frame_times_ms(n: int, opts: ImageOptions) -> np.ndarray | None:
    """Time of each frame in ms, or None when there is no time information."""
    if opts.times_ms is not None:
        t = np.asarray(opts.times_ms, dtype=np.float64)
        if t.shape != (n,):
            raise ValueError(f"the times array has {t.size} values, but there are {n} frames")
        return t + opts.time_offset_ms if opts.times_source == CINE_HEADER else t
    if opts.frame_rate_hz is not None:
        _check_rate(opts.frame_rate_hz)
        return opts.time_offset_ms + 1000.0 * np.arange(n) / float(opts.frame_rate_hz)
    return None


def time_source(opts: ImageOptions) -> str:
    if opts.times_ms is not None:
        if opts.times_source:
            return opts.times_source
        return "times_key" if opts.times_key else "times_array"
    return "frame_rate" if opts.frame_rate_hz is not None else "none"


def header_time_options(opts: ImageOptions, output) -> ImageOptions:
    """``opts`` with the cine-header frame times of ``output`` (a RunOutput) when it has them.

    Used only when neither a frame rate nor a times array is given. The time
    is image number / header frame rate (ms from the camera trigger, image 0)
    plus the time offset (kept in ``time_offset_ms``).
    """
    times = getattr(output, "frame_times_ms", None)
    if times is None or opts.frame_rate_hz is not None or opts.times_ms is not None:
        return opts
    off = float(opts.time_offset_ms)
    note = "time from camera trigger" if off == 0 else f"time from camera trigger {off:+g} ms"
    rate = output.metadata.get("input_cine", {}).get("frame_rate_hz")
    return replace(opts, times_ms=np.asarray(times, dtype=np.float64), times_source=CINE_HEADER,
                   times_note=note, header_rate_hz=rate)


def color_limits(tau_true: np.ndarray, scale: str) -> tuple[float, float]:
    """(vmin, vmax): fixed 0-8, or 0 to the 99th percentile of all finite corrected values."""
    if scale == "fixed":
        return FIXED_LIMITS
    if scale != "auto":
        raise ValueError(f"image scale must be 'fixed' or 'auto', got {scale!r}")
    flat = np.asarray(tau_true).ravel()
    sample = flat[:: max(1, math.ceil(flat.size / _AUTO_SAMPLE_MAX))]
    sample = sample[np.isfinite(sample)]
    hi = float(np.percentile(sample, 99)) if sample.size else 0.0
    return 0.0, max(hi, _VMAX_MIN)


def images_metadata(opts: ImageOptions, tau_true: np.ndarray, limits: tuple[float, float] | None = None) -> dict:
    """The images block of metadata.json (also checks the options against the data)."""
    n = np.asarray(tau_true).shape[0]
    t = frame_times_ms(n, opts)
    vmin, vmax = limits if limits is not None else color_limits(tau_true, opts.scale)
    return {
        "folder": IMAGE_DIR, "png": opts.png, "gif": opts.gif, "scale": opts.scale,
        "vmin": vmin, "vmax": vmax, "cmap": opts.cmap, "gif_fps": opts.gif_fps, "gif_step": opts.gif_step,
        "time_source": time_source(opts),
        "frame_rate_hz": opts.frame_rate_hz if opts.header_rate_hz is None else opts.header_rate_hz,
        "time_offset_ms": opts.time_offset_ms, "times_key": opts.times_key,
        "first_time_ms": None if t is None else float(t[0]), "last_time_ms": None if t is None else float(t[-1]),
        "note": "display only - use the saved arrays for quantitative work",
    }


def frame_name(i: int, n: int) -> str:
    """1-based file name, 4 digits (more when n >= 10000)."""
    return f"frame_{i + 1:0{max(4, len(str(n)))}d}.png"


def _labels(n: int, opts: ImageOptions) -> list[tuple[str, str]]:
    t = frame_times_ms(n, opts)
    if t is None:
        return [(f"Frame {k + 1}/{n}", "") for k in range(n)]
    if opts.times_ms is not None:
        sub = opts.times_note
    else:
        sub = "time from first frame" if opts.time_offset_ms == 0 else ""
    return [(f"t = {v:.3f} ms", sub) for v in t]


class _Renderer:
    """One Agg figure, reused for every frame (set_data only)."""

    def __init__(self, meas0, true0, vmin, vmax, cmap_name):
        from matplotlib import colormaps
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        cmap = colormaps[cmap_name].with_extremes(bad="magenta")
        self.fig = Figure(figsize=(10.0, 4.8), dpi=100)
        self.canvas = FigureCanvasAgg(self.fig)
        axes = self.fig.subplots(1, 2)
        self.ims = []
        for ax, title, img in zip(axes, ("Measured τ", "Corrected τ"), (meas0, true0)):
            self.ims.append(ax.imshow(img, vmin=vmin, vmax=vmax, cmap=cmap))
            ax.set_title(title)
            ax.axis("off")
        self.fig.colorbar(self.ims[1], ax=list(axes), fraction=0.046, pad=0.03, label="τ (display only)")
        self.title = self.fig.suptitle("", fontsize=14)
        self.sub = self.fig.text(0.5, 0.03, "", ha="center", fontsize=9)

    def frame(self, meas, true, title: str, sub: str) -> np.ndarray:
        self.ims[0].set_data(meas)
        self.ims[1].set_data(true)
        self.title.set_text(title)
        self.sub.set_text(sub)
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[..., :3].copy()


def _remove_stale(img_dir: Path, keep: set[str]) -> list[str]:
    """Delete our image names (frame_N.png, animation.gif) not in ``keep``; return the ones that failed."""
    failed: list[str] = []
    for p in sorted(img_dir.iterdir()):
        if (_FRAME_RE.fullmatch(p.name) or p.name == GIF_NAME) and p.name not in keep:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                failed.append(f"{IMAGE_DIR}/{p.name}")
    return failed


def remove_images(out_dir: Path) -> list[str]:
    """Delete earlier images of ours in out_dir/images (an export without images).

    Other files are kept; the folder is removed only when it is then empty.
    Returns the names that could not be deleted.
    """
    img_dir = Path(out_dir) / IMAGE_DIR
    if not img_dir.is_dir():
        return []
    failed = _remove_stale(img_dir, set())
    try:
        if not any(img_dir.iterdir()):
            img_dir.rmdir()
    except OSError:
        pass
    return failed


def render_images(
    tau_meas: np.ndarray,
    tau_true: np.ndarray,
    out_dir: Path,
    opts: ImageOptions,
    progress: Callable[[float], None] | None = None,
    limits: tuple[float, float] | None = None,
    not_deleted: list[str] | None = None,
) -> list[Path]:
    """Write out_dir/images/frame_NNNN.png (opts.png) and animation.gif (opts.gif).

    Files are written to temp names and moved into place at the end. After
    that, earlier frame_*.png / animation.gif that this run does not write are
    deleted (a failed render keeps the earlier set); names that could not be
    deleted are appended to ``not_deleted``. Other files are not touched.
    ``limits`` are the colour limits when the caller computed them already.
    """
    from PIL import Image

    tau_meas, tau_true = np.asarray(tau_meas), np.asarray(tau_true)
    if tau_true.ndim == 1 or tau_meas.ndim == 1:
        raise ValueError(ROI_MESSAGE)
    if tau_true.ndim == 2:
        tau_meas, tau_true = tau_meas[None], tau_true[None]
    if tau_true.ndim != 3 or tau_meas.shape != tau_true.shape:
        raise ValueError(f"images need (frames, H, W) stacks of the same shape, got {tau_meas.shape}, {tau_true.shape}")
    n = tau_true.shape[0]
    labels = _labels(n, opts)
    vmin, vmax = limits if limits is not None else color_limits(tau_true, opts.scale)
    gif_idx = set(range(0, n, opts.gif_step)) if opts.gif else set()
    todo = list(range(n)) if opts.png else sorted(gif_idx)

    img_dir = Path(out_dir) / IMAGE_DIR
    img_dir.mkdir(parents=True, exist_ok=True)
    names = {i: frame_name(i, n) for i in range(n)} if opts.png else {}

    tag = uuid.uuid4().hex[:8]
    staged: list[tuple[Path, Path]] = []
    gif_frames = []
    try:
        if todo:
            r = _Renderer(tau_meas[todo[0]], tau_true[todo[0]], vmin, vmax, opts.cmap)
        for done, i in enumerate(todo, 1):
            rgb = r.frame(tau_meas[i], tau_true[i], *labels[i])
            if opts.png:
                tmp = img_dir / f".tmp-{tag}-{names[i]}"
                staged.append((tmp, img_dir / names[i]))
                Image.fromarray(rgb).save(tmp, format="PNG", compress_level=3)
            if i in gif_idx:
                gif_frames.append(Image.fromarray(rgb).quantize(256, method=Image.Quantize.MEDIANCUT))
            if progress is not None:
                progress(0.97 * done / len(todo))
        if gif_frames:
            tmp = img_dir / f".tmp-{tag}-{GIF_NAME}"
            staged.append((tmp, img_dir / GIF_NAME))
            gif_frames[0].save(tmp, format="GIF", save_all=True, append_images=gif_frames[1:],
                               duration=round(1000.0 / opts.gif_fps), loop=0)
        for tmp, final in staged:
            os.replace(tmp, final)
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    failed = _remove_stale(img_dir, {final.name for _, final in staged})
    if not_deleted is not None:
        not_deleted.extend(failed)
    if progress is not None:
        progress(1.0)
    return [final for _, final in staged]
