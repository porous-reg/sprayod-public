"""The CLI and the GUI must give identical results for the same inputs.

The two front ends build RunParams in separate functions (cli._params and
FormState.to_params). This test catches any future difference.
"""
import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from sprayod.cli import main as cli_main  # noqa: E402
from sprayod.gui.main_window import MainWindow  # noqa: E402

CAMERA = {"half_angle": "10", "diameter": "7", "focal": "85", "fnumber": "2.8", "distance": "500"}


@pytest.fixture(autouse=True)
def no_boxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)


def _gui(qtbot, corrector, fields: dict, out):
    w = MainWindow(corrector=corrector)
    qtbot.addWidget(w)
    w.set_field("input_type", fields["input_type"])  # first: it controls which fields are used
    for name, value in fields.items():
        w.set_field(name, value)
    with qtbot.waitSignal(w.run_done, timeout=30000):
        w.start_run()
    assert w.last_output is not None, w.status_label.text()
    with qtbot.waitSignal(w.export_done, timeout=30000):
        assert w.export_to(out) is True
    assert (out / "tau_true.npz").exists(), w.status_label.text()


def _cli(fields: dict, out):
    argv = ["correct"]
    for name, value in fields.items():
        argv += ["--" + name.replace("_", "-"), str(value)]
    assert cli_main(argv + ["--out", str(out)]) == 0


def _same_outputs(a, b, arrays):
    for name in arrays:
        with np.load(a / f"{name}.npz") as x, np.load(b / f"{name}.npz") as y:
            assert sorted(x.files) == sorted(y.files), name
            for k in x.files:
                assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape, (name, k)
                assert x[k].tobytes() == y[k].tobytes(), (name, k)
    ma = json.loads((a / "metadata.json").read_text(encoding="utf-8"))
    mb = json.loads((b / "metadata.json").read_text(encoding="utf-8"))
    for m in (ma, mb):
        del m["timestamp_utc"]
        del m["arguments"]["out"]
    assert ma == mb


def test_plvf_cli_equals_gui(qtbot, corrector, tmp_path):
    src = tmp_path / "plvf.npz"
    np.savez(src, plvf=np.linspace(0.0005, 0.007, 3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8))
    fields = {"input_type": "plvf", "input": str(src), "plvf_unit": "mm", **CAMERA}
    _gui(qtbot, corrector, fields, tmp_path / "gui")
    _cli(fields, tmp_path / "cli")
    _same_outputs(tmp_path / "gui", tmp_path / "cli", ("tau_true", "flags", "plvf_true"))


def test_collection_angle_cli_equals_gui(qtbot, corrector, tmp_path):
    src = tmp_path / "plvf.npz"
    np.savez(src, plvf=np.linspace(0.0005, 0.007, 3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8))
    fields = {"input_type": "plvf", "input": str(src), "plvf_unit": "mm", "half_angle": "10", "diameter": "7",
              "collection_angle": "1.739"}
    _gui(qtbot, corrector, {**fields, "use_angle": True}, tmp_path / "gui")
    _cli(fields, tmp_path / "cli")
    _same_outputs(tmp_path / "gui", tmp_path / "cli", ("tau_true", "flags", "plvf_true"))


def test_odmap_cli_equals_gui(qtbot, corrector, tmp_path):
    src = tmp_path / "od.npz"
    np.savez(src, od=np.linspace(0.2, 3.0, 2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8))
    fields = {"input_type": "odmap", "input": str(src), "od_base": "e", **CAMERA}
    _gui(qtbot, corrector, fields, tmp_path / "gui")
    _cli(fields, tmp_path / "cli")
    assert not (tmp_path / "gui" / "plvf_true.npz").exists()
    _same_outputs(tmp_path / "gui", tmp_path / "cli", ("tau_true", "flags"))


def test_raw_frames_cli_equals_gui(qtbot, corrector, tmp_path):
    src = tmp_path / "v.npy"
    a = np.concatenate([np.full((1, 8, 8), 50.0), np.full((2, 8, 8), 2000.0), np.linspace(800, 1500, 4 * 64).reshape(4, 8, 8)])
    np.save(src, a.astype(np.float32))
    fields = {"input_type": "raw", "input": str(src), "frames": "3:7", "i0_frames": "1:3", "dark_frames": "0:1",
              **CAMERA}
    _gui(qtbot, corrector, fields, tmp_path / "gui")
    _cli(fields, tmp_path / "cli")
    _same_outputs(tmp_path / "gui", tmp_path / "cli", ("tau_true", "flags"))
