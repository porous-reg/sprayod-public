import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox, QWidget  # noqa: E402

from sprayod.gui.form import LABELS  # noqa: E402
from sprayod.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture(autouse=True)
def boxes(monkeypatch):
    """Record message boxes instead of opening modal dialogs."""
    calls = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: calls.append(("warning", a)))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: calls.append(("information", a)))
    return calls


@pytest.fixture
def win(qtbot, corrector):
    w = MainWindow(corrector=corrector)
    qtbot.addWidget(w)
    w.show()
    return w


def fill_plvf(w, path):
    w.set_field("input_type", "plvf")
    w.set_field("input", str(path))
    w.set_field("plvf_unit", "mm")
    w.set_field("half_angle", "10")
    w.set_field("diameter", "7")
    w.set_field("focal", "85")
    w.set_field("fnumber", "2.8")
    w.set_field("distance", "500")


def run_and_wait(qtbot, w, timeout=30000):
    with qtbot.waitSignal(w.run_done, timeout=timeout):
        w.start_run()


def export_and_wait(qtbot, w, path, timeout=30000):
    with qtbot.waitSignal(w.export_done, timeout=timeout):
        assert w.export_to(path) is True


def test_widgets_have_object_names(win):
    for name in ("run_button", "export_button", "progress_bar", "status_label",
                 "camera_label", "input_type_combo"):
        assert win.findChild(QWidget, name) is not None, name


def test_run_and_export(qtbot, win, tmp_path, plvf_file):
    fill_plvf(win, plvf_file)
    assert not win.export_button.isEnabled()
    run_and_wait(qtbot, win)
    assert win.last_output is not None and win.export_button.isEnabled()
    assert not list(tmp_path.glob("out*"))  # nothing written before Export
    export_and_wait(qtbot, win, tmp_path / "out")
    assert (tmp_path / "out" / "tau_true.npz").exists()
    assert str(tmp_path / "out") in win.status_label.text()
    assert win.run_button.isEnabled() and win.export_button.isEnabled()


def test_run_keeps_event_loop_alive(qtbot, win, plvf_40_frames):
    fill_plvf(win, plvf_40_frames)
    seen = []
    win.progress_bar.valueChanged.connect(seen.append)
    run_and_wait(qtbot, win)
    assert len(seen) >= 2
    assert win.progress_bar.value() == win.progress_bar.maximum()
    assert win.last_output is not None


def test_domain_error_shown(qtbot, win, plvf_file, boxes):
    fill_plvf(win, plvf_file)
    win.set_field("half_angle", "35")
    run_and_wait(qtbot, win)
    assert "0–30" in win.status_label.text()
    assert any(kind == "warning" for kind, _ in boxes)
    assert win.last_output is None and not win.export_button.isEnabled()
    assert win.run_button.isEnabled()


def test_missing_fields_message(win, boxes):
    win.set_field("input_type", "plvf")
    win.start_run()
    text = win.status_label.text()
    for f in ("input", "plvf_unit", "half_angle", "diameter", "focal", "fnumber", "distance"):
        assert LABELS[f] in text, f
    assert win.run_thread is None
    assert any(kind == "warning" for kind, _ in boxes)


def visible(w, name):
    return w.findChild(QWidget, name).isVisibleTo(w)


def test_input_type_switch_visibility(win):
    win.set_field("input_type", "raw")
    assert visible(win, "i0") and visible(win, "dark") and visible(win, "roi")
    assert not visible(win, "plvf_unit") and not visible(win, "od_base")
    win.set_field("input_type", "plvf")
    assert visible(win, "plvf_unit") and visible(win, "q_ext")
    assert not visible(win, "i0") and not visible(win, "saturation")
    win.set_field("input_type", "odmap")
    assert visible(win, "od_base") and not visible(win, "plvf_unit") and not visible(win, "i0")


def test_magnification_toggle(win):
    assert visible(win, "distance") and not visible(win, "magnification")
    win.set_field("use_magnification", True)
    assert visible(win, "magnification") and not visible(win, "distance")


def test_hidden_raw_fields_not_sent_for_plvf(qtbot, win, plvf_file):
    win.set_field("i0", "C:/nowhere/i0.npz")  # typed while raw, then switched away
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    assert win.last_output is not None, win.status_label.text()


def test_form_change_invalidates_result(qtbot, win, plvf_file):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    assert win.export_button.isEnabled()
    win.set_field("half_angle", "12")
    assert win.last_output is None and not win.export_button.isEnabled()


def test_change_during_run_discards_result(qtbot, win, plvf_40_frames):
    fill_plvf(win, plvf_40_frames)
    with qtbot.waitSignal(win.run_done, timeout=30000):
        win.start_run()
        win.set_field("diameter", "8")
    assert win.last_output is None and not win.export_button.isEnabled()


def test_export_without_result_writes_nothing(win, tmp_path, boxes):
    assert win.export_to(tmp_path / "out") is False
    assert not (tmp_path / "out").exists()
    assert boxes


def test_camera_label_live(win):
    win.set_field("focal", "85")
    win.set_field("fnumber", "2.8")
    win.set_field("distance", "500")
    assert win.camera_label.text() == "θc = 1.739°"


def test_collection_angle_mode(win):
    assert not visible(win, "collection_angle") and visible(win, "focal")
    win.set_field("use_angle", True)
    win.set_field("collection_angle", "1.5")
    assert visible(win, "collection_angle")
    for n in ("focal", "fnumber", "use_magnification", "distance", "magnification"):
        assert not visible(win, n), n
    assert win.camera_label.text() == "θc = 1.500°"
    win.set_field("use_angle", False)
    assert visible(win, "focal") and visible(win, "distance") and not visible(win, "collection_angle")


def test_collection_angle_run_done_text(qtbot, win, plvf_file):
    fill_plvf(win, plvf_file)  # lens fields stay filled; angle mode ignores them
    win.set_field("use_angle", True)
    win.set_field("collection_angle", "1.739")
    run_and_wait(qtbot, win)
    assert win.last_output is not None, win.status_label.text()
    assert win.last_output.camera.camera_input == "angle"
    assert "θc = 1.739°" in win.status_label.text() and "N_eq" not in win.status_label.text()


def test_close_during_run(qtbot, win, plvf_40_frames):
    fill_plvf(win, plvf_40_frames)
    win.start_run()
    t = win.run_thread
    assert t is not None
    win.close()
    assert not t.isRunning()
    qtbot.wait(50)  # late queued signals must be ignored without error
    assert win.last_output is None


def test_worker_stops_at_next_progress_point_when_interrupted(qtbot, corrector, plvf_40_frames):
    from PySide6.QtCore import QThread, Qt

    from sprayod.gui.worker import Worker
    from sprayod.pipeline import RunParams

    params = RunParams("plvf", plvf_40_frames, 10.0, 7.0, 85.0, 2.8, plvf_unit="mm", distance=500.0)
    thread = QThread()
    worker = Worker(params, corrector)
    worker.moveToThread(thread)
    got = []
    worker.progress.connect(lambda f, s: thread.requestInterruption(), Qt.DirectConnection)
    worker.finished.connect(lambda o: got.append("finished"), Qt.DirectConnection)
    worker.failed.connect(lambda m: got.append(m), Qt.DirectConnection)
    worker.stopped.connect(thread.quit, Qt.DirectConnection)
    thread.started.connect(worker.run)
    thread.start()
    assert thread.wait(10000)
    assert got == []


def test_results_panel_follows_run(qtbot, win, plvf_file):
    fill_plvf(win, plvf_file)
    assert win.results.measured_image is None
    run_and_wait(qtbot, win)
    assert win.results.measured_image is not None
    assert "Flagged" in win.results.summary_label.text()
    win.set_field("diameter", "8")  # result invalidated
    assert win.results.measured_image is None and win.results.summary_label.text() == ""


def test_export_unexpected_error(qtbot, win, plvf_file, boxes, monkeypatch):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)

    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("sprayod.gui.worker.export", boom)
    export_and_wait(qtbot, win, plvf_file.parent / "o")
    assert "Unexpected error during export: kaboom" in win.status_label.text()
    assert any(kind == "warning" for kind, _ in boxes)


def test_wait_for_orphans_joins_threads(qtbot):
    from PySide6.QtCore import QThread

    from sprayod.gui import main_window

    t = QThread()
    t.start()
    main_window._orphans.add(t)
    t.finished.connect(lambda: main_window._orphans.discard(t))
    t.quit()
    main_window.wait_for_orphans()
    assert not t.isRunning() and not main_window._orphans


# ---------- export in a background thread ----------
@pytest.fixture
def blocked_save(monkeypatch):
    """Replace save_result with one that waits until the test releases it."""
    import threading

    gate = threading.Event()
    calls = []

    def fake(out_dir, *a, **k):
        calls.append("started")
        assert gate.wait(20), "test did not release the save"
        calls.append("done")
        return [], []

    monkeypatch.setattr("sprayod.pipeline.save_result", fake)
    return gate, calls


def test_export_returns_immediately_and_shows_busy(qtbot, win, tmp_path, plvf_file, blocked_save):
    gate, calls = blocked_save
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    with qtbot.waitSignal(win.export_done, timeout=20000):
        assert win.export_to(tmp_path / "out") is True  # returns while the save still waits
        assert "Saving" in win.status_label.text()
        assert not win.run_button.isEnabled() and not win.export_button.isEnabled()
        assert win.progress_bar.maximum() == 0  # busy indicator
        win.start_run()  # ignored while saving
        assert win.run_thread is None
        assert win.export_to(tmp_path / "out2") is False  # one save at a time
        gate.set()
    assert calls == ["started", "done"]
    assert win.run_button.isEnabled() and win.export_button.isEnabled()
    assert win.progress_bar.maximum() == 1000
    assert "Saved" in win.status_label.text()


def test_export_failure_shows_error_and_reenables(qtbot, win, tmp_path, plvf_file, boxes, monkeypatch):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)

    def disk_full(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("sprayod.pipeline.save_result", disk_full)
    export_and_wait(qtbot, win, tmp_path / "out")
    assert "Export failed: disk full" in win.status_label.text()
    assert any(kind == "warning" for kind, _ in boxes)
    assert win.run_button.isEnabled() and win.export_button.isEnabled()
    assert win.progress_bar.maximum() == 1000
    assert win.last_output is not None  # the result is kept for another try


def test_export_not_deleted_warning(qtbot, win, tmp_path, plvf_file, boxes, monkeypatch):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    monkeypatch.setattr("sprayod.pipeline.save_result", lambda *a, **k: ([], ["flags.tif"]))
    export_and_wait(qtbot, win, tmp_path / "out")
    assert any(kind == "warning" and "flags.tif" in a[2] for kind, a in boxes)


def test_close_during_export_waits_for_save(qtbot, win, tmp_path, plvf_file, blocked_save):
    import threading

    gate, calls = blocked_save
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    assert win.export_to(tmp_path / "out") is True
    t = win.export_thread
    qtbot.waitUntil(lambda: calls == ["started"], timeout=10000)
    threading.Timer(0.3, gate.set).start()
    win.close()  # must block until the save has ended
    assert calls == ["started", "done"]
    assert not t.isRunning()
    qtbot.wait(50)  # late queued signals must be ignored without error


def test_export_button_strips_quoted_out_dir(qtbot, win, tmp_path, plvf_file):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    win.set_field("out_dir", f' "{tmp_path / "res"}" ')  # Windows "Copy as path"
    with qtbot.waitSignal(win.export_done, timeout=30000):
        win.export_button.click()
    assert (tmp_path / "res" / "tau_true.npz").exists()


# ---------- images ----------
def test_image_fields_do_not_invalidate_result(qtbot, win, plvf_file):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    for name, value in (("images_png", True), ("images_gif", True), ("image_scale", "auto"),
                        ("frame_rate", "67200"), ("time_offset_ms", "1"), ("gif_fps", "5"), ("gif_step", "2")):
        win.set_field(name, value)
        assert win.last_output is not None and win.export_button.isEnabled(), name


def test_export_with_images(qtbot, win, tmp_path, plvf_40_frames):
    fill_plvf(win, plvf_40_frames)
    run_and_wait(qtbot, win)
    win.set_field("images_png", True)
    win.set_field("images_gif", True)
    win.set_field("frame_rate", "67200")
    win.set_field("gif_step", "4")
    seen = []
    win.progress_bar.valueChanged.connect(seen.append)
    export_and_wait(qtbot, win, tmp_path / "out", timeout=60000)
    img = tmp_path / "out" / "images"
    assert len(list(img.glob("frame_*.png"))) == 40 and (img / "animation.gif").exists()
    assert len(seen) >= 2  # determinate progress while the images are written
    assert "Saved" in win.status_label.text()


def test_export_bad_image_field_shows_error(qtbot, win, tmp_path, plvf_file, boxes):
    fill_plvf(win, plvf_file)
    run_and_wait(qtbot, win)
    win.set_field("images_png", True)
    win.set_field("gif_fps", "0")
    assert win.export_to(tmp_path / "out") is False
    assert LABELS["gif_fps"] in win.status_label.text()
    assert not (tmp_path / "out").exists()


def test_frame_fields_visibility(win):
    win.set_field("input_type", "raw")
    assert visible(win, "frames") and visible(win, "i0_frames") and visible(win, "dark_frames")
    win.set_field("input_type", "plvf")
    assert visible(win, "frames") and not visible(win, "i0_frames") and not visible(win, "dark_frames")


def test_raw_run_with_i0_frames_from_input(qtbot, win, tmp_path):
    import numpy as np

    a = np.concatenate([np.full((3, 6, 6), 2000.0), np.full((4, 6, 6), 1000.0)]).astype(np.float32)
    np.save(tmp_path / "v.npy", a)
    win.set_field("input_type", "raw")
    for k, v in {"input": str(tmp_path / "v.npy"), "frames": "3:7", "i0_frames": "0:3", "half_angle": "10",
                 "diameter": "7", "focal": "85", "fnumber": "2.8", "distance": "500"}.items():
        win.set_field(k, v)
    run_and_wait(qtbot, win)
    out = win.last_output
    assert out is not None, win.status_label.text()
    assert out.tau_meas.shape == (4, 6, 6) and out.metadata["i0_source"]["frames_averaged"] == 3


def test_corrupt_cine_shows_error(qtbot, win, tmp_path, boxes):
    (tmp_path / "bad.cine").write_bytes(bytes(200))
    win.set_field("input_type", "raw")
    for k, v in {"input": str(tmp_path / "bad.cine"), "frames": "1:2", "i0_frames": "0:1", "half_angle": "10",
                 "diameter": "7", "focal": "85", "fnumber": "2.8", "distance": "500"}.items():
        win.set_field(k, v)
    run_and_wait(qtbot, win)
    assert win.last_output is None
    assert "not a readable Phantom cine file" in win.status_label.text()


def test_progress_text_names_r_step():
    from sprayod.gui.main_window import progress_text
    assert "Computing R" in progress_text(0.4, "correct")
    assert progress_text(0.5, "correct") == "Correcting… 50%"
    assert progress_text(0.2, "load") == "Loading… 20%"
