import json
from pathlib import Path

import numpy as np
import pytest

from sprayod.cli import main
from sprayod.domain import DomainError
from sprayod.pipeline import ExportReport, InputError, RunParams, compute, export

CAM = dict(half_angle=10, diameter=7, focal=135, fnumber=2.8, distance=1230)


def _plvf(tmp_path, frames=2, name="p.npz"):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, plvf=np.full((frames, 8, 8), 0.002, np.float32))
    return p


def _params(p, **kw):
    return RunParams(input_type="plvf", input=p, key="plvf", plvf_unit="mm", **{**CAM, **kw})


def test_compute_matches_cli(tmp_path):
    out = compute(_params(_plvf(tmp_path)))
    assert out.camera.n_eq == pytest.approx(2.8) and out.result.tau_true.shape == (2, 8, 8)
    assert out.plvf_true is not None and out.metadata["half_angle_deg"] == 10


def test_compute_reports_progress(tmp_path):
    calls = []
    compute(_params(_plvf(tmp_path, frames=40)), progress=lambda f, s: calls.append((f, s)))
    stages = []
    for _, s in calls:
        if not stages or stages[-1] != s:
            stages.append(s)
    assert stages == ["load", "convert", "correct", "done"]
    fr = [f for f, _ in calls]
    assert fr == sorted(fr) and fr[-1] == 1.0 and all(0 <= f <= 1 for f in fr)


def test_compute_domain_error_message(tmp_path):
    with pytest.raises(DomainError, match="0–30"):
        compute(_params(_plvf(tmp_path), half_angle=35))


def test_export_returns_files(tmp_path):
    out = compute(_params(_plvf(tmp_path)))
    rep = export(out, tmp_path / "o")
    assert isinstance(rep, ExportReport)
    names = {f.name for f in rep.files}
    assert {"tau_true.npz", "metadata.json"} <= names and rep.not_deleted == []
    assert json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))["half_angle_deg"] == 10


def test_pipeline_unicode_paths(tmp_path):
    base = tmp_path / "최종 결과 및 코드"
    out = compute(_params(_plvf(base, name="입력.npz")))
    rep = export(out, base / "결과")
    assert (base / "결과" / "tau_true.npz").exists() and rep.not_deleted == []


def _odmap_args(tmp_path, out):
    np.save(tmp_path / "od.npy", np.full((2, 8, 8), 0.5, np.float32))
    return ["correct", "--input-type", "odmap", "--input", str(tmp_path / "od.npy"), "--od-base", "e",
            "--half-angle", "10", "--diameter", "7", "--focal", "135", "--fnumber", "2.8",
            "--distance", "1230", "--out", str(out)]


def _block_unlink(monkeypatch, name):
    real = Path.unlink

    def fake(self, *a, **k):
        if self.name == name:
            raise PermissionError("locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", fake)


def test_export_stale_delete_failure_warns(tmp_path, monkeypatch):
    d = tmp_path / "o"
    export(compute(_params(_plvf(tmp_path))), d)
    assert (d / "plvf_true.npz").exists()
    np.save(tmp_path / "od.npy", np.full((2, 8, 8), 0.5, np.float32))
    od = compute(RunParams(input_type="odmap", input=tmp_path / "od.npy", od_base="e", **CAM))
    _block_unlink(monkeypatch, "plvf_true.npz")
    rep = export(od, d)
    assert rep.not_deleted == ["plvf_true.npz"] and (d / "tau_true.npz").exists()


def test_cli_stale_delete_failure_rc0(tmp_path, monkeypatch, capsys):
    d = tmp_path / "o"
    export(compute(_params(_plvf(tmp_path))), d)
    _block_unlink(monkeypatch, "plvf_true.npz")
    assert main(_odmap_args(tmp_path, d)) == 0
    assert "could not delete old output plvf_true.npz" in capsys.readouterr().err


def test_domain_limits(domain):
    lim = domain.limits()
    assert lim.pop("collection_angle_deg") == pytest.approx((0.393029, 3.141130), abs=1e-6)
    assert lim == {"half_angle_deg": (0, 30), "n_eq": (1, 8), "diameter_um": (2.5, 21.5)}


def _angle_params(tmp_path, theta, **kw):
    return _params(_plvf(tmp_path), focal=None, fnumber=None, distance=None, collection_angle=theta, **kw)


def test_collection_angle_equals_lens(tmp_path):
    lens = compute(_params(_plvf(tmp_path)))
    ang = compute(_angle_params(tmp_path, lens.camera.theta_c_deg))
    assert np.array_equal(lens.result.tau_true, ang.result.tau_true, equal_nan=True)
    assert ang.metadata["camera"]["camera_input"] == "angle" and "n_eq" not in ang.metadata["camera"]
    assert lens.metadata["camera"]["camera_input"] == "lens" and "n_eq" not in lens.metadata["camera"]


@pytest.mark.parametrize("theta,ok", [(0.394, True), (3.141, True), (0.39, False), (3.1412, False)])
def test_collection_angle_bounds(tmp_path, theta, ok):
    p = _angle_params(tmp_path, theta)
    if ok:
        compute(p)
    else:
        with pytest.raises(DomainError, match=r"collection angle 0\.394–3\.141 deg") as e:
            compute(p)
        assert "equivalent F-stop" not in str(e.value)


@pytest.mark.parametrize("bad", [0.0, -1.0, 90.0, float("nan")])
def test_collection_angle_invalid_is_clear_error(tmp_path, bad):
    with pytest.raises(ValueError, match="collection angle"):
        compute(_angle_params(tmp_path, bad))


BOTH = "collection angle or the lens .*not both"
NONE = r"give the collection angle, or the lens focal length and F-number \(with distance or magnification\)"


def test_camera_inputs_exclusive(tmp_path):
    with pytest.raises(InputError, match=BOTH):
        compute(_params(_plvf(tmp_path), collection_angle=1.0))  # lens fields still set
    with pytest.raises(InputError, match=BOTH):
        compute(_angle_params(tmp_path, 1.0, magnification=0.1))
    with pytest.raises(InputError, match=NONE) as e:
        compute(_params(_plvf(tmp_path), focal=None, fnumber=None, distance=None))
    assert "not both" not in str(e.value)
    with pytest.raises(InputError, match=NONE):  # incomplete lens group
        compute(_params(_plvf(tmp_path), fnumber=None))
    with pytest.raises(InputError, match="--distance or --magnification"):
        compute(_params(_plvf(tmp_path), distance=None))


def test_export_records_out_and_format(tmp_path):
    out = compute(_params(_plvf(tmp_path)))
    export(out, tmp_path / "o", "tif")
    args = json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))["arguments"]
    assert args["out"] == str(tmp_path / "o") and args["format"] == "tif"
    assert "out" not in out.metadata["arguments"]


def test_export_with_images(tmp_path):
    from sprayod.images import ImageOptions

    out = compute(_params(_plvf(tmp_path, frames=3)))
    seen = []
    rep = export(out, tmp_path / "o", images=ImageOptions(scale="auto"), progress=seen.append)
    assert [p.name for p in rep.images] == ["frame_0001.png", "frame_0002.png", "frame_0003.png", "animation.gif"]
    assert rep.warnings == [] and seen[-1] == pytest.approx(1.0)
    meta = json.loads((tmp_path / "o" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["images"]["scale"] == "auto" and meta["images"]["time_source"] == "none"
    assert meta["images"]["vmax"] >= 0.1


def test_export_without_images_has_empty_lists(tmp_path):
    rep = export(compute(_params(_plvf(tmp_path))), tmp_path / "o")
    assert rep.images == [] and rep.warnings == []


def test_export_without_images_removes_earlier_images(tmp_path):
    from sprayod.images import ImageOptions

    out = compute(_params(_plvf(tmp_path, frames=2)))
    export(out, tmp_path / "o", images=ImageOptions())
    (tmp_path / "o" / "images" / "notes.txt").write_text("user")
    rep = export(out, tmp_path / "o")
    assert [p.name for p in (tmp_path / "o" / "images").iterdir()] == ["notes.txt"]
    assert rep.not_deleted == []
    (tmp_path / "o" / "images" / "notes.txt").unlink()
    export(out, tmp_path / "o", images=ImageOptions())
    export(out, tmp_path / "o")
    assert not (tmp_path / "o" / "images").exists()


def test_export_auto_limits_computed_once(tmp_path, monkeypatch):
    from sprayod import images, pipeline

    calls = []
    real = images.color_limits

    def counted(*a):
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(images, "color_limits", counted)
    monkeypatch.setattr(pipeline, "color_limits", counted)
    export(compute(_params(_plvf(tmp_path))), tmp_path / "o", images=images.ImageOptions(scale="auto"))
    assert len(calls) == 1
