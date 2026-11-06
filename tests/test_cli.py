import json
import subprocess
import sys

import numpy as np
import pytest

import sprayod
from sprayod.cli import main
from sprayod.domain import FLAG_SATURATED

CAM = ["--half-angle", "10", "--diameter", "7", "--focal", "135", "--fnumber", "2.8", "--distance", "1230"]


def _plvf_args(tmp_path, out="o"):
    np.savez(tmp_path / "p.npz", plvf=np.full((2, 8, 8), 0.002, np.float32))
    return ["correct", "--input-type", "plvf", "--input", str(tmp_path / "p.npz"), "--key", "plvf",
            "--plvf-unit", "mm", "--q-ext", "auto", *CAM, "--out", str(tmp_path / out)]


def test_cli_plvf_end_to_end(tmp_path):
    np.savez(tmp_path / "p.npz", plvf=np.full((2, 8, 8), 0.002, np.float32))
    rc = main(["correct", "--input-type", "plvf", "--input", str(tmp_path / "p.npz"), "--key", "plvf",
               "--plvf-unit", "mm", "--q-ext", "auto", "--half-angle", "10", "--diameter", "7",
               "--focal", "135", "--fnumber", "2.8", "--distance", "1230", "--out", str(tmp_path / "o")])
    assert rc == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert meta["camera"]["internal_ref_fstop"] == pytest.approx(2.8) and meta["half_angle_deg"] == 10
    with np.load(tmp_path / "o" / "tau_true.npz") as z:
        assert z["tau_true"].shape == (2, 8, 8)
    assert (tmp_path / "o" / "plvf_true.npz").exists()
    for name in ("flags.npz", "preview.png", "preview.gif"):
        assert (tmp_path / "o" / name).exists()
    assert meta["sprayod_version"] == sprayod.__version__
    assert meta["engine"] == "a1_resid_nunes"
    assert len(meta["model_sha256"]) == 64 and "flag_fraction" in meta and "warnings" in meta
    assert meta["timestamp_utc"].endswith("+00:00") or meta["timestamp_utc"].endswith("Z")
    assert "natural log" in meta["units"]
    assert meta["arguments"]["plvf_unit"] == "mm"
    assert not [p for p in (tmp_path / "o").iterdir() if p.name.startswith(".tmp")]


def _angle_args(tmp_path, *cam):
    args = _plvf_args(tmp_path)
    i = args.index("--focal")
    return args[:i] + ["--collection-angle", *cam] + args[i + 6:]  # drop --focal/--fnumber/--distance


def test_cli_collection_angle(tmp_path):
    rc = main(_angle_args(tmp_path, "1.5718"))
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert rc == 0 and meta["camera"]["camera_input"] == "angle"
    assert meta["camera"]["collection_half_angle_deg"] == pytest.approx(1.5718)
    assert meta["camera"]["working_distance_mm"] is None and "n_eq" not in meta["camera"]


@pytest.mark.parametrize("extra", [
    ["--focal", "135", "--fnumber", "2.8", "--distance", "1230"], ["--magnification", "0.1"], ["--focal", "135"],
])
def test_cli_collection_angle_with_lens_fails(tmp_path, capsys, extra):
    rc = main(_angle_args(tmp_path, "1.5", *extra))
    err = capsys.readouterr().err
    assert rc != 0 and "collection angle or the lens" in err and "not both" in err and "Traceback" not in err
    assert not (tmp_path / "o").exists()


def test_cli_no_camera_fails(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    i = args.index("--focal")
    assert main(args[:i] + args[i + 6:]) == 2
    err = capsys.readouterr().err
    assert "give the collection angle, or the lens focal length and F-number" in err and "not both" not in err


@pytest.mark.parametrize("value", ["0", "-1", "90", "nan"])
def test_cli_bad_collection_angle_exit_2(tmp_path, capsys, value):
    assert main(_angle_args(tmp_path, value)) == 2
    err = capsys.readouterr().err
    assert "collection angle" in err and "Traceback" not in err


@pytest.mark.parametrize("fmt,ext", [("tif", "tif"), ("mat", "mat")])
def test_cli_formats(tmp_path, fmt, ext):
    rc = main(_plvf_args(tmp_path) + ["--format", fmt])
    assert rc == 0
    assert (tmp_path / "o" / f"tau_true.{ext}").exists() and (tmp_path / "o" / f"flags.{ext}").exists()


def test_cli_out_of_domain_exit_2(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    args[args.index("--half-angle") + 1] = "35"
    assert main(args) == 2
    assert "0–30" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_rejects_angle_flag():
    with pytest.raises(SystemExit):
        main(["correct", "--angle", "10"])


def test_cli_odmap_requires_base(tmp_path, capsys):
    np.save(tmp_path / "od.npy", np.full((1, 4, 4), 0.5, np.float32))
    args = ["correct", "--input-type", "odmap", "--input", str(tmp_path / "od.npy"), *CAM, "--out", str(tmp_path / "o")]
    assert main(args) == 2
    assert "--od-base" in capsys.readouterr().err
    assert main(args + ["--od-base", "10"]) == 0


def test_cli_plvf_requires_unit_and_raw_requires_i0(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    i = args.index("--plvf-unit")
    assert main(args[:i] + args[i + 2:]) == 2
    assert "--plvf-unit" in capsys.readouterr().err
    np.save(tmp_path / "I.npy", np.full((1, 4, 4), 1000.0, np.float32))
    assert main(["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), *CAM,
                 "--out", str(tmp_path / "o2")]) == 2
    assert "--i0" in capsys.readouterr().err


def test_cli_missing_file_exit_2(tmp_path, capsys):
    args = ["correct", "--input-type", "odmap", "--od-base", "e", "--input", str(tmp_path / "nope.npy"), *CAM,
            "--out", str(tmp_path / "o")]
    assert main(args) == 2
    assert capsys.readouterr().err


def test_cli_bad_camera_exit_2(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    args[args.index("--fnumber") + 1] = "-1"
    assert main(args) == 2


def test_cli_raw_saturation_flag(tmp_path):
    I = np.full((3, 4, 4), 1000.0, np.float32)
    I0 = np.full((4, 4), 4000.0, np.float32)
    I0[1, 2] = 4095
    np.save(tmp_path / "I.npy", I)
    np.save(tmp_path / "I0.npy", I0)
    rc = main(["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
               "--saturation", "4095", *CAM, "--out", str(tmp_path / "o")])
    assert rc == 0
    with np.load(tmp_path / "o" / "flags.npz") as z:
        f = z["flags"]
    assert (f[:, 1, 2] & FLAG_SATURATED).all()
    assert np.count_nonzero(f & FLAG_SATURATED) == 3
    assert not (tmp_path / "o" / "plvf_true.npz").exists()


def test_cli_raw_roi_mode(tmp_path):
    np.save(tmp_path / "I.npy", np.full((3, 6, 6), 1000.0, np.float32))
    np.save(tmp_path / "I0.npy", np.full((6, 6), 4000.0, np.float32))
    rc = main(["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
               "--roi", "1:4,2:5", *CAM, "--out", str(tmp_path / "o")])
    assert rc == 0
    with np.load(tmp_path / "o" / "tau_true.npz") as z:
        assert z["tau_true"].shape == (3,)
    assert (tmp_path / "o" / "preview.png").exists()


@pytest.mark.parametrize("roi", ["100:600,0:6", "0:6,0:7", "6:8,0:6"])
def test_cli_roi_exceeding_image_exit_2(tmp_path, capsys, roi):
    np.save(tmp_path / "I.npy", np.full((3, 6, 6), 1000.0, np.float32))
    np.save(tmp_path / "I0.npy", np.full((6, 6), 4000.0, np.float32))
    rc = main(["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
               "--roi", roi, *CAM, "--out", str(tmp_path / "o")])
    assert rc == 2
    assert "6x6" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_console_script_module_runs():
    r = subprocess.run([sys.executable, "-m", "sprayod.cli", "correct", "--angle", "10"], capture_output=True, text=True)
    assert r.returncode == 2


def test_cli_records_png_folder_order(tmp_path):
    from PIL import Image

    d = tmp_path / "pngs"; d.mkdir()
    for i in (10, 2, 1):
        Image.fromarray(np.full((4, 4), 100 + i, dtype=np.uint8)).save(d / f"f_{i}.png")
    np.save(tmp_path / "I0.npy", np.full((4, 4), 200.0, np.float32))
    rc = main(["correct", "--input-type", "raw", "--input", str(d), "--i0", str(tmp_path / "I0.npy"),
               *CAM, "--out", str(tmp_path / "o")])
    assert rc == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    files = meta["input_files"]
    assert files["count"] == 3 and files["first"] == "f_1.png" and files["last"] == "f_10.png"
    assert files["names"] == ["f_1.png", "f_2.png", "f_10.png"]
    assert "input_files" in meta and "i0_files" not in meta


def test_cli_rerun_into_same_out_removes_stale_outputs(tmp_path):
    out = tmp_path / "o"
    assert main(_plvf_args(tmp_path)) == 0
    assert (out / "plvf_true.npz").exists() and (out / "preview.gif").exists()
    np.save(tmp_path / "od.npy", np.full((2, 8, 8), 0.5, np.float32))
    odmap = ["correct", "--input-type", "odmap", "--od-base", "e", "--input", str(tmp_path / "od.npy"), *CAM,
             "--out", str(out)]
    assert main(odmap) == 0
    assert not list(out.glob("plvf_true.*"))
    assert main(odmap + ["--format", "tif"]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["flags.tif", "metadata.json", "preview.gif", "preview.png", "tau_true.tif"]


def test_cli_rerun_roi_removes_stale_gif(tmp_path):
    np.save(tmp_path / "I.npy", np.full((3, 6, 6), 1000.0, np.float32))
    np.save(tmp_path / "I0.npy", np.full((6, 6), 4000.0, np.float32))
    base = ["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
            *CAM, "--out", str(tmp_path / "o")]
    assert main(base) == 0 and (tmp_path / "o" / "preview.gif").exists()
    (tmp_path / "o" / "notes.txt").write_text("user file")
    assert main(base + ["--roi", "1:4,2:5"]) == 0
    assert not (tmp_path / "o" / "preview.gif").exists()
    assert (tmp_path / "o" / "notes.txt").exists()  # files that are not ours are kept


def test_cli_metadata_has_card_sha256(tmp_path):
    import hashlib
    from importlib import resources

    assert main(_plvf_args(tmp_path)) == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    card = resources.files("sprayod.models").joinpath("model_card.json").read_bytes()
    assert meta["card_sha256"] == hashlib.sha256(card).hexdigest()


def _raw_args(tmp_path, I, I0, *extra):
    np.save(tmp_path / "I.npy", np.asarray(I, np.float32))
    np.save(tmp_path / "I0.npy", np.asarray(I0, np.float32))
    return ["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
            *extra, *CAM, "--out", str(tmp_path / "o")]


def test_cli_i0_stack_with_other_frame_count_is_averaged(tmp_path):
    I = np.full((3, 4, 4), 1000.0)
    I0 = np.stack([np.full((4, 4), v) for v in (1000.0, 2000.0, 3000.0, 4000.0)])  # mean 2500
    I0[0, 1, 1] = 4095.0
    assert main(_raw_args(tmp_path, I, I0, "--saturation", "4095")) == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert meta["i0_frames_averaged"] == 4
    with np.load(tmp_path / "o" / "flags.npz") as z:
        f = z["flags"]
    assert (f[:, 1, 1] & FLAG_SATURATED).all()  # saturated in any I0 frame
    assert np.count_nonzero(f & FLAG_SATURATED) == 3


def test_cli_i0_averaged_values_and_dark_stack(tmp_path):
    from sprayod.io import od_from_raw

    I = np.full((3, 4, 4), 1000.0)
    I0 = np.stack([np.full((4, 4), v) for v in (2000.0, 3000.0)])
    dark = np.stack([np.full((4, 4), v) for v in (10.0, 20.0, 30.0, 40.0, 50.0)])  # mean 30
    np.save(tmp_path / "D.npy", dark.astype(np.float32))
    assert main(_raw_args(tmp_path, I, I0, "--dark", str(tmp_path / "D.npy"))) == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert meta["i0_frames_averaged"] == 2 and meta["dark_frames_averaged"] == 5
    with np.load(tmp_path / "o" / "tau_true.npz") as z:
        got = z["tau_true"]
    from sprayod.engine import Corrector
    from sprayod.domain import Condition

    tau_meas = np.full((3, 4, 4), -np.log((1000.0 - 30.0) / (2500.0 - 30.0)), np.float32)
    want = Corrector().correct(tau_meas, Condition(10, 2.8, 7.0)).tau_true
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_cli_i0_stack_same_frame_count_is_per_frame(tmp_path):
    I = np.full((3, 4, 4), 1000.0)
    I0 = np.stack([np.full((4, 4), v) for v in (2000.0, 3000.0, 4000.0)])
    assert main(_raw_args(tmp_path, I, I0)) == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert "i0_frames_averaged" not in meta
    with np.load(tmp_path / "o" / "tau_true.npz") as z:
        t = z["tau_true"]
    assert t[0, 0, 0] < t[1, 0, 0] < t[2, 0, 0]


@pytest.mark.parametrize("flag,value", [
    ("--wavelength", "0"), ("--wavelength", "-525"), ("--wavelength", "nan"), ("--wavelength", "inf"),
    ("--n-particle", "0"), ("--n-particle", "-1.3"), ("--n-particle", "nan"),
    ("--q-ext", "inf"), ("--q-ext", "nan"), ("--q-ext", "0"), ("--q-ext", "-2"),
])
def test_cli_rejects_bad_optics_numbers(tmp_path, capsys, flag, value):
    args = _plvf_args(tmp_path)
    if flag == "--q-ext":
        args[args.index("--q-ext") + 1] = value
    else:
        args += [flag, value]
    assert main(args) == 2
    err = capsys.readouterr().err
    assert flag in err and "Traceback" not in err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("shape", [(5,), (2, 3, 8, 8)])
def test_cli_rejects_bad_input_ndim(tmp_path, capsys, shape):
    np.save(tmp_path / "od.npy", np.full(shape, 0.5, np.float32))
    args = ["correct", "--input-type", "odmap", "--od-base", "e", "--input", str(tmp_path / "od.npy"), *CAM,
            "--out", str(tmp_path / "o")]
    assert main(args) == 2
    assert "2-D" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_rejects_bad_i0_ndim(tmp_path, capsys):
    assert main(_raw_args(tmp_path, np.full((2, 4, 4), 1000.0), np.full((1, 2, 4, 4), 4000.0))) == 2
    assert "--i0" in capsys.readouterr().err


# ---------- images ----------
def test_cli_images_png_gif_with_frame_rate(tmp_path):
    rc = main(_plvf_args(tmp_path) + ["--images", "png,gif", "--frame-rate", "67200", "--gif-step", "2"])
    assert rc == 0
    img = tmp_path / "o" / "images"
    assert sorted(p.name for p in img.iterdir()) == ["animation.gif", "frame_0001.png", "frame_0002.png"]
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    im = meta["images"]
    assert im["png"] and im["gif"] and im["gif_step"] == 2 and im["scale"] == "fixed"
    assert im["time_source"] == "frame_rate" and im["frame_rate_hz"] == 67200
    assert [im["vmin"], im["vmax"]] == [0, 8]


def test_cli_no_images_by_default(tmp_path):
    assert main(_plvf_args(tmp_path)) == 0
    assert not (tmp_path / "o" / "images").exists()
    assert "images" not in json.loads((tmp_path / "o" / "metadata.json").read_text())


def test_cli_frame_rate_and_times_key_exclusive(tmp_path, capsys):
    rc = main(_plvf_args(tmp_path) + ["--images", "png", "--frame-rate", "67200", "--times-key", "t"])
    assert rc == 2
    assert "--frame-rate" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [
    ["--images", "jpg"], ["--gif-fps", "0"], ["--gif-step", "0"], ["--frame-rate", "-1"],
    ["--frame-rate", "inf"], ["--time-offset-ms", "nan"],
])
def test_cli_bad_image_options_exit_2(tmp_path, capsys, extra):
    assert main(_plvf_args(tmp_path) + ["--images", "png,gif", *extra]) == 2
    assert "error" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_times_key_length_mismatch_exit_2(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    np.savez(tmp_path / "p.npz", plvf=np.full((2, 8, 8), 0.002, np.float32), t=np.array([0.1, 0.2, 0.3]))
    assert main(args + ["--images", "png", "--times-key", "t"]) == 2
    assert not (tmp_path / "o").exists()


def test_cli_images_roi_mode_warns_and_skips(tmp_path, capsys):
    np.save(tmp_path / "I.npy", np.full((3, 6, 6), 1000.0, np.float32))
    np.save(tmp_path / "I0.npy", np.full((6, 6), 4000.0, np.float32))
    argv = ["correct", "--input-type", "raw", "--input", str(tmp_path / "I.npy"), "--i0", str(tmp_path / "I0.npy"),
            "--roi", "1:4,2:5", *CAM, "--out", str(tmp_path / "o"), "--images", "png,gif"]
    assert main(argv) == 0
    assert "ROI mode" in capsys.readouterr().err
    assert (tmp_path / "o" / "tau_true.npz").exists() and not (tmp_path / "o" / "images").exists()


def test_cli_times_key_on_shipped_example(tmp_path):
    from pathlib import Path

    ex = Path(__file__).resolve().parents[1] / "examples" / "g2_plvf" / "iso_octane_G2_PLVF_4frames.npz"
    argv = ["correct", "--input-type", "plvf", "--input", str(ex), "--key", "plvf", "--plvf-unit", "mm",
            *CAM, "--out", str(tmp_path / "o"), "--images", "png,gif", "--times-key", "time_from_first_cell_ms"]
    assert main(argv) == 0
    assert len(list((tmp_path / "o" / "images").glob("frame_*.png"))) == 4
    im = json.loads((tmp_path / "o" / "metadata.json").read_text())["images"]
    assert im["time_source"] == "times_key" and im["times_key"] == "time_from_first_cell_ms"


def test_cli_offset_with_times_key_exit_2(tmp_path, capsys):
    args = _plvf_args(tmp_path)
    np.savez(tmp_path / "p.npz", plvf=np.full((2, 8, 8), 0.002, np.float32), t=np.array([0.1, 0.2]))
    assert main(args + ["--images", "png", "--times-key", "t", "--time-offset-ms", "1"]) == 2
    assert "--time-offset-ms" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_gif_fps_above_50_exit_2(tmp_path, capsys):
    assert main(_plvf_args(tmp_path) + ["--images", "gif", "--gif-fps", "60"]) == 2
    assert "50" in capsys.readouterr().err


def test_cli_render_failure_exit_2(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("sprayod.pipeline.render_images", boom)
    assert main(_plvf_args(tmp_path) + ["--images", "png"]) == 2
    assert "disk full" in capsys.readouterr().err


# ---------- frame ranges and I0 from frames ----------
def _video_args(tmp_path, *extra):
    a = np.concatenate([np.full((1, 4, 4), 50.0), np.full((2, 4, 4), 2000.0), np.full((4, 4, 4), 1000.0)])
    a = a.astype(np.float32)
    np.save(tmp_path / "v.npy", a)
    return ["correct", "--input-type", "raw", "--input", str(tmp_path / "v.npy"), *extra, *CAM,
            "--out", str(tmp_path / "o")]


def test_cli_frames_and_i0_frames(tmp_path):
    assert main(_video_args(tmp_path, "--frames", "3:7", "--i0-frames", "1:3", "--dark-frames", "0:1")) == 0
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text())
    assert meta["input_frames"] == {"frames": "3:7", "frames_used": 4, "file_frame_count": 7}
    assert meta["i0_source"]["frames"] == "1:3" and meta["i0_source"]["frames_averaged"] == 2
    assert meta["dark_source"]["frames"] == "0:1"
    with np.load(tmp_path / "o" / "tau_true.npz") as z:
        assert z["tau_true"].shape == (4, 4, 4)


@pytest.mark.parametrize("extra,word", [
    (["--frames", "5:2", "--i0-frames", "0:3"], "--frames"),
    (["--frames", "3:7", "--i0-frames=-1:3"], "--i0-frames"),
    (["--frames", "3:7", "--i0-frames", "0:3", "--dark-frames", "0:1:0"], "--dark-frames"),
    (["--frames", "3:7"], "--i0 or --i0-frames"),
    (["--frames", "30:40", "--i0-frames", "0:3"], "7 frames"),
])
def test_cli_bad_frame_options_exit_2(tmp_path, capsys, extra, word):
    assert main(_video_args(tmp_path, *extra)) == 2
    err = capsys.readouterr().err
    assert word in err and "Traceback" not in err
    assert not (tmp_path / "o").exists()


def test_cli_jpeg_warning_on_stderr(tmp_path, capsys):
    from PIL import Image

    d = tmp_path / "jpgs"
    d.mkdir()
    for i in range(3):
        Image.fromarray(np.full((8, 8), 200 if i == 0 else 80, np.uint8)).save(d / f"f_{i}.jpg", quality=95)
    rc = main(["correct", "--input-type", "raw", "--input", str(d), "--frames", "1:3", "--i0-frames", "0:1",
               *CAM, "--out", str(tmp_path / "o")])
    assert rc == 0
    assert "JPEG is lossy" in capsys.readouterr().err


def test_cli_corrupt_cine_exit_2(tmp_path, capsys):
    (tmp_path / "bad.cine").write_bytes(bytes(range(200)))
    rc = main(["correct", "--input-type", "raw", "--input", str(tmp_path / "bad.cine"), "--frames", "1:2",
               "--i0-frames", "0:1", *CAM, "--out", str(tmp_path / "o")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not a readable Phantom cine file" in err and "Traceback" not in err
