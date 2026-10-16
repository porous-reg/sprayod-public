"""Frame ranges, I0/dark from frames of a file, image folders and cine time labels in the pipeline."""
import json

import numpy as np
import pytest
from PIL import Image

from sprayod.domain import FLAG_SATURATED
from sprayod.images import ImageOptions
from sprayod.pipeline import InputError, RunParams, compute, export

CAM = dict(half_angle=10, diameter=7, focal=135, fnumber=2.8, distance=1230)


def _raw(path, **kw):
    return RunParams(input_type="raw", input=path, **{**CAM, **kw})


def _video(tmp_path, n_ref=4, n_spray=6, ref=(2000.0, 3000.0), spray=1000.0):
    """Frames 0..n_ref-1 are no-spray (alternating values of ``ref``), the rest are spray."""
    refs = [np.full((4, 4), ref[k % len(ref)], np.float32) for k in range(n_ref)]
    sprays = [np.full((4, 4), spray, np.float32) for _ in range(n_spray)]
    p = tmp_path / "video.npy"
    np.save(p, np.stack(refs + sprays))
    return p


def test_frames_select_input_frames_and_metadata(tmp_path):
    np.savez(tmp_path / "p.npz", plvf=np.stack([np.full((4, 4), 0.001 * (k + 1), np.float32) for k in range(6)]))
    p = RunParams(input_type="plvf", input=tmp_path / "p.npz", plvf_unit="mm", frames="1:6:2", **CAM)
    out = compute(p)
    assert out.tau_meas.shape == (3, 4, 4)
    assert out.tau_meas[0, 0, 0] < out.tau_meas[1, 0, 0] < out.tau_meas[2, 0, 0]
    m = out.metadata["input_frames"]
    assert m == {"frames": "1:6:2", "frames_used": 3, "file_frame_count": 6}
    assert out.metadata["arguments"]["frames"] == "1:6:2"


def test_bad_frames_is_input_error(tmp_path):
    with pytest.raises(InputError, match="--frames"):
        compute(_raw(_video(tmp_path), i0_frames="0:4", frames="9:2"))
    with pytest.raises(InputError, match="--i0-frames"):
        compute(_raw(_video(tmp_path), i0_frames="0"))


def test_i0_frames_from_input_file_are_averaged(tmp_path):
    out = compute(_raw(_video(tmp_path), frames="4:10", i0_frames="0:4"))
    want = -np.log(1000.0 / 2500.0)
    np.testing.assert_allclose(out.tau_meas, want, rtol=1e-6)
    src = out.metadata["i0_source"]
    assert src["file"].endswith("video.npy") and src["same_as_input"] is True
    assert src["frames"] == "0:4" and src["frames_averaged"] == 4 and src["file_frame_count"] == 10
    assert not any("overlap" in w for w in out.warnings)


def test_i0_frames_overlapping_input_frames_warns(tmp_path):
    out = compute(_raw(_video(tmp_path), i0_frames="0:4"))  # input = all frames, I0 frames inside them
    assert any("overlap" in w for w in out.warnings)


def test_i0_frames_one_frame_from_input(tmp_path):
    out = compute(_raw(_video(tmp_path), frames="4:10", i0_frames="1:2"))
    np.testing.assert_allclose(out.tau_meas, -np.log(1000.0 / 3000.0), rtol=1e-6)
    assert out.metadata["i0_source"]["frames_averaged"] == 1


def test_i0_frames_saturation_uses_every_frame(tmp_path):
    a = np.load(_video(tmp_path))
    a[2, 1, 1] = 4095.0
    np.save(tmp_path / "video.npy", a)
    out = compute(_raw(tmp_path / "video.npy", frames="4:10", i0_frames="0:4", saturation=4095))
    f = out.result.flags
    assert (f[:, 1, 1] & FLAG_SATURATED).all() and np.count_nonzero(f & FLAG_SATURATED) == 6


def test_i0_frames_of_separate_file_are_always_averaged(tmp_path):
    np.save(tmp_path / "I.npy", np.full((2, 4, 4), 1000.0, np.float32))
    np.save(tmp_path / "ref.npy", np.stack([np.full((4, 4), v, np.float32) for v in (9.0, 2000.0, 4000.0)]))
    out = compute(_raw(tmp_path / "I.npy", i0=tmp_path / "ref.npy", i0_frames="1:3"))  # 2 frames, like the input
    np.testing.assert_allclose(out.tau_meas, -np.log(1000.0 / 3000.0), rtol=1e-6)
    assert out.metadata["i0_source"]["frames_averaged"] == 2


def test_i0_frames_from_separate_i0_file(tmp_path):
    np.save(tmp_path / "I.npy", np.full((3, 4, 4), 1000.0, np.float32))
    np.save(tmp_path / "ref.npy", np.stack([np.full((4, 4), v, np.float32) for v in (9.0, 2000.0, 4000.0, 9.0)]))
    out = compute(_raw(tmp_path / "I.npy", i0=tmp_path / "ref.npy", i0_frames="1:3"))
    np.testing.assert_allclose(out.tau_meas, -np.log(1000.0 / 3000.0), rtol=1e-6)
    src = out.metadata["i0_source"]
    assert src["same_as_input"] is False and src["frames"] == "1:3" and src["frames_averaged"] == 2


def test_dark_frames_from_input_file(tmp_path):
    a = np.concatenate([np.full((2, 4, 4), 100.0), np.full((2, 4, 4), 2100.0), np.full((3, 4, 4), 1100.0)])
    np.save(tmp_path / "v.npy", a.astype(np.float32))
    out = compute(_raw(tmp_path / "v.npy", frames="4:7", i0_frames="2:4", dark_frames="0:2"))
    np.testing.assert_allclose(out.tau_meas, -np.log(1000.0 / 2000.0), rtol=1e-6)
    d = out.metadata["dark_source"]
    assert d["frames"] == "0:2" and d["frames_averaged"] == 2 and d["same_as_input"] is True


def test_raw_needs_i0_or_i0_frames(tmp_path):
    with pytest.raises(InputError, match="--i0 or --i0-frames"):
        compute(_raw(_video(tmp_path)))


@pytest.mark.parametrize("field", ["i0_frames", "dark_frames"])
def test_frames_options_only_for_raw(tmp_path, field):
    np.savez(tmp_path / "p.npz", plvf=np.full((2, 4, 4), 0.002, np.float32))
    p = RunParams(input_type="plvf", input=tmp_path / "p.npz", plvf_unit="mm", **{field: "0:1"}, **CAM)
    with pytest.raises(InputError, match="only valid for --input-type raw"):
        compute(p)


def test_jpeg_folder_warns(tmp_path):
    d = tmp_path / "jpgs"
    d.mkdir()
    for i in range(3):
        Image.fromarray(np.full((8, 8), 60 if i else 200, np.uint8)).save(d / f"f_{i}.jpg", quality=95)
    out = compute(_raw(d, frames="1:3", i0_frames="0:1"))
    assert any("JPEG is lossy; intensities are changed; OD is biased" in w for w in out.warnings)
    assert out.metadata["input_files"]["count"] == 2 and out.metadata["input_files"]["first"] == "f_1.jpg"
    assert out.metadata["i0_files"]["names"] == ["f_0.jpg"]


# ---------- cine time labels ----------
@pytest.fixture
def fake_cine(tmp_path):
    from sprayod.io import cine
    from tests.io.test_cine import write_cine

    cine._header_cached.cache_clear()
    # stored images 0-9 are the no-spray reference (raw 3064), the rest have spray (raw 1564)
    a = np.concatenate([np.full((10, 8, 8), 3064), np.full((20, 8, 8), 1564)])
    a[3, 2, 2] = 4064  # one I0 frame reaches the white level
    return write_cine(tmp_path / "shot.cine", a, first=-10, rate=1000.0)


def test_cine_tau_uses_counts_above_black(fake_cine):
    out = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))
    np.testing.assert_allclose(out.tau_meas[:, 0, 0], -np.log(1500.0 / 3000.0), rtol=1e-6)
    assert out.metadata["input_cine"]["black_level"] == 64 and "BlackLevel" in out.metadata["input_cine"]["values"]
    assert "BlackLevel" in out.metadata["i0_source"]["values"]


def test_cine_automatic_saturation_level(fake_cine):
    out = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))
    sat = out.metadata["saturation"]
    assert sat["level"] == 4000.0 and "WhiteLevel" in sat["source"]
    f = out.result.flags
    assert (f[:, 2, 2] & FLAG_SATURATED).all() and np.count_nonzero(f & FLAG_SATURATED) == 2
    explicit = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10", saturation=5000))
    assert explicit.metadata["saturation"]["source"] == "--saturation"
    assert not np.count_nonzero(explicit.result.flags & FLAG_SATURATED)


def test_cine_guard_names_the_i0_option(fake_cine, monkeypatch):
    from sprayod.io import cine

    monkeypatch.setattr(cine, "MAX_BYTES", 5 * 8 * 8 * 4)
    with pytest.raises(InputError, match=r"--i0-frames.*I0 frames field"):
        compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))


def test_corrupt_cine_is_input_error(tmp_path):
    p = tmp_path / "bad.cine"
    p.write_bytes(bytes(200))
    with pytest.raises(InputError, match="not a readable Phantom cine file"):
        compute(_raw(p, frames="1:2", i0_frames="0:1"))


def test_cine_header_time_labels(fake_cine, tmp_path):
    out = compute(_raw(fake_cine, frames="12:16", i0_frames="0:10"))
    assert out.metadata["input_cine"]["frame_rate_hz"] == 1000.0
    np.testing.assert_allclose(out.frame_times_ms, [2.0, 3.0, 4.0, 5.0])  # image number / rate
    rep = export(out, tmp_path / "o", images=ImageOptions(png=True, gif=False))
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))
    im = meta["images"]
    assert im["time_source"] == "cine header" and im["first_time_ms"] == pytest.approx(2.0)
    assert im["last_time_ms"] == pytest.approx(5.0) and im["frame_rate_hz"] == 1000.0
    assert len(rep.images) == 4


def test_cine_header_times_with_offset_and_label(fake_cine):
    from sprayod.images import _labels, header_time_options

    out = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))
    opts = header_time_options(ImageOptions(), out)
    assert _labels(2, opts)[0] == ("t = 2.000 ms", "time from camera trigger")
    shifted = header_time_options(ImageOptions(time_offset_ms=-1.5), out)
    assert _labels(2, shifted)[0][0] == "t = 0.500 ms"
    assert shifted.time_offset_ms == -1.5


def test_cine_header_offset_kept_in_metadata(fake_cine, tmp_path):
    out = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))
    export(out, tmp_path / "o", images=ImageOptions(png=True, gif=False, time_offset_ms=-1.5))
    im = json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))["images"]
    assert im["time_offset_ms"] == -1.5 and im["first_time_ms"] == pytest.approx(0.5)


def test_cine_frame_rate_overrides_header(fake_cine, tmp_path):
    out = compute(_raw(fake_cine, frames="12:14", i0_frames="0:10"))
    export(out, tmp_path / "o", images=ImageOptions(png=True, gif=False, frame_rate_hz=500.0))
    im = json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))["images"]
    assert im["time_source"] == "frame_rate" and im["last_time_ms"] == pytest.approx(2.0)


def test_non_cine_has_no_header_times(tmp_path):
    out = compute(_raw(_video(tmp_path), frames="4:10", i0_frames="0:4"))
    assert out.frame_times_ms is None
