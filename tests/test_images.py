import math

import numpy as np
import pytest
from PIL import Image

from sprayod.images import ImageOptions, color_limits, frame_times_ms, render_images


def _stack(n, h=12, w=10):
    rng = np.random.default_rng(0)
    meas = rng.uniform(0, 3, (n, h, w)).astype(np.float32)
    true = (meas * 2).astype(np.float32)
    true[0, 0, 0] = np.nan
    return meas, true


# ---------- frame times ----------
def test_frame_times_from_rate():
    t = frame_times_ms(5, ImageOptions(frame_rate_hz=67200))
    assert t[0] == 0.0 and t[1] == pytest.approx(0.014881, abs=1e-6)
    assert len(t) == 5


def test_frame_times_rate_with_offset():
    t = frame_times_ms(3, ImageOptions(frame_rate_hz=1000, time_offset_ms=0.5))
    assert list(t) == pytest.approx([0.5, 1.5, 2.5])


def test_frame_times_from_array_wins():
    t = frame_times_ms(3, ImageOptions(times_ms=np.array([0.1, 0.2, 0.3]), frame_rate_hz=1000))
    assert list(t) == pytest.approx([0.1, 0.2, 0.3])


def test_frame_times_length_mismatch():
    with pytest.raises(ValueError, match="3"):
        frame_times_ms(3, ImageOptions(times_ms=np.array([0.1, 0.2])))


def test_frame_times_none():
    assert frame_times_ms(4, ImageOptions()) is None


@pytest.mark.parametrize("bad", [0, -5, math.inf, math.nan])
def test_frame_times_bad_rate(bad):
    with pytest.raises(ValueError):
        frame_times_ms(4, ImageOptions(frame_rate_hz=bad))


# ---------- colour limits ----------
def test_color_limits_fixed():
    assert color_limits(np.zeros((2, 3, 3)), "fixed") == (0.0, 8.0)


def test_color_limits_auto():
    _, true = _stack(3)
    lo, hi = color_limits(true, "auto")
    assert lo == 0.0
    finite = true[np.isfinite(true)]
    assert hi == pytest.approx(np.percentile(finite, 99), rel=1e-6)


def test_color_limits_auto_minimum():
    assert color_limits(np.zeros((2, 3, 3)), "auto") == (0.0, 0.1)
    assert color_limits(np.full((2, 3, 3), np.nan), "auto") == (0.0, 0.1)


def test_color_limits_auto_large_is_sampled():
    big = np.ones((3, 1000, 1000), np.float32)  # 3M values > 2M sample cap
    assert color_limits(big, "auto") == (0.0, pytest.approx(1.0))


def test_color_limits_bad_scale():
    with pytest.raises(ValueError):
        color_limits(np.zeros((1, 2, 2)), "log")


# ---------- render ----------
def test_render_writes_pngs_and_gif(tmp_path):
    meas, true = _stack(5)
    files = render_images(meas, true, tmp_path, ImageOptions(gif_step=2, frame_rate_hz=67200))
    pngs = sorted((tmp_path / "images").glob("frame_*.png"))
    assert [p.name for p in pngs] == [f"frame_{i:04d}.png" for i in range(1, 6)]
    sizes = set()
    for p in pngs:
        assert p.stat().st_size > 0
        with Image.open(p) as im:
            sizes.add(im.size)
    assert len(sizes) == 1
    gif = tmp_path / "images" / "animation.gif"
    assert gif.exists() and gif in files and len(files) == 6
    with Image.open(gif) as im:
        assert im.n_frames == 3  # frames 0, 2, 4
        assert im.size == sizes.pop()
        assert im.info.get("loop") == 0
        assert im.info.get("duration") == 100
    assert not [p for p in (tmp_path / "images").iterdir() if p.name.startswith(".tmp")]


def test_render_progress_and_gif_only(tmp_path):
    meas, true = _stack(4)
    seen = []
    files = render_images(meas, true, tmp_path, ImageOptions(png=False, gif_fps=5), progress=seen.append)
    assert [p.name for p in files] == ["animation.gif"]
    assert seen and seen[-1] == pytest.approx(1.0)
    with Image.open(files[0]) as im:
        assert im.n_frames == 4 and im.info.get("duration") == 200


def test_render_removes_stale_frames_keeps_other_files(tmp_path):
    meas, true = _stack(5)
    render_images(meas, true, tmp_path, ImageOptions())
    (tmp_path / "images" / "notes.txt").write_text("user")
    render_images(meas[:2], true[:2], tmp_path, ImageOptions(gif=False))
    names = sorted(p.name for p in (tmp_path / "images").iterdir())
    assert names == ["frame_0001.png", "frame_0002.png", "notes.txt"]


def test_render_roi_mode_raises(tmp_path):
    with pytest.raises(ValueError, match="ROI mode"):
        render_images(np.ones(4), np.ones(4), tmp_path, ImageOptions())


def test_render_with_times_array(tmp_path):
    meas, true = _stack(2)
    files = render_images(meas, true, tmp_path, ImageOptions(times_ms=np.array([0.5, 1.786]), scale="auto"))
    assert len(files) == 3


def test_options_validation():
    for bad in (dict(gif_fps=0), dict(gif_step=0), dict(gif_step=1.5), dict(scale="log")):
        with pytest.raises(ValueError):
            ImageOptions(**bad)
