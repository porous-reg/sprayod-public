import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import numpy as np  # noqa: E402

from sprayod.gui.results import ResultsPanel  # noqa: E402
from sprayod.pipeline import RunParams, compute  # noqa: E402

BASE = dict(half_angle=10.0, diameter=7.0, focal=85.0, fnumber=2.8, distance=500.0)


def _plvf(tmp_path, n=3):
    arr = np.linspace(0.0005, 0.007, n * 64, dtype=np.float32).reshape(n, 8, 8)
    arr[1] *= 0.3  # frame 1 is the faintest, so the brightest frame is not the first
    np.savez(tmp_path / "p.npz", plvf=arr)
    return tmp_path / "p.npz"


@pytest.fixture
def run_output_3frames(tmp_path, corrector):
    p = RunParams(input_type="plvf", input=_plvf(tmp_path), plvf_unit="mm", **BASE)
    return compute(p, corrector=corrector)


@pytest.fixture
def run_output_with_warning(tmp_path, corrector):
    p = RunParams(input_type="plvf", input=_plvf(tmp_path), plvf_unit="mm", wavelength=532.0, **BASE)
    out = compute(p, corrector=corrector)
    assert out.warnings
    return out


@pytest.fixture
def run_output_roi(tmp_path, corrector):
    rng = np.random.default_rng(0)
    i0 = np.full((16, 16), 1000.0, np.float32)
    frames = i0 * np.exp(-np.array([0.5, 1.0, 2.0, 1.5]))[:, None, None]
    frames = frames + rng.normal(0, 0.5, frames.shape)
    np.savez(tmp_path / "raw.npz", raw=frames.astype(np.float32))
    np.savez(tmp_path / "i0.npz", i0=i0)
    p = RunParams(input_type="raw", input=tmp_path / "raw.npz", i0=tmp_path / "i0.npz",
                  roi="2:10,2:10", **BASE)
    out = compute(p, corrector=corrector)
    assert out.tau_meas.ndim == 1
    return out


@pytest.fixture
def panel(qtbot):
    w = ResultsPanel()
    qtbot.addWidget(w)
    w.show()
    return w


def test_show_output_sets_slider(panel, run_output_3frames):
    out = run_output_3frames
    panel.show_output(out)
    assert panel.frame_slider.maximum() == 2 and panel.frame_slider.minimum() == 0
    assert panel.current_frame() == int(np.argmax(out.tau_meas.reshape(3, -1).mean(axis=1)))
    assert panel.current_frame() != 1


def test_slider_changes_frame(panel, run_output_3frames):
    panel.show_output(run_output_3frames)
    panel.frame_slider.setValue(0)
    np.testing.assert_array_equal(
        np.ma.getdata(panel.corrected_image.get_array()), run_output_3frames.result.tau_true[0])
    np.testing.assert_array_equal(
        np.ma.getdata(panel.measured_image.get_array()), run_output_3frames.tau_meas[0])
    assert panel.corrected_image.get_clim() == (0, 8)


def test_summary_text(panel, run_output_with_warning):
    out = run_output_with_warning
    panel.show_output(out)
    text = panel.summary_label.text()
    assert f"Flagged: {out.result.flag_fraction:.2%}" in text
    for w in out.warnings:
        assert w in text


def test_curve_plotted(panel, run_output_3frames):
    out = run_output_3frames
    panel.show_output(out)
    np.testing.assert_allclose(panel.curve_line.get_xdata(), out.result.curve_od)
    np.testing.assert_allclose(panel.curve_line.get_ydata(), out.result.curve_true)


def test_roi_mode_hides_slider(panel, run_output_roi):
    panel.show_output(run_output_roi)
    assert not panel.frame_slider.isVisible()
    assert panel.measured_image is None
    assert len(panel.frames_lines) == 2
    assert len(panel.frames_lines[0].get_ydata()) == 4


def test_nan_pixels_do_not_break(panel, run_output_3frames):
    out = run_output_3frames
    out.tau_meas[0, 0, 0] = np.nan
    out.result.tau_true[0, 0, 0] = np.nan
    panel.show_output(out)
    panel.frame_slider.setValue(0)


def test_clear(panel, run_output_3frames):
    panel.show_output(run_output_3frames)
    panel.clear()
    assert panel.measured_image is None and panel.corrected_image is None
    assert panel.summary_label.text() == ""
    assert not panel.frame_slider.isVisible()
