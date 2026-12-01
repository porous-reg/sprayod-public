"""PO1 mass validation: 417 injection-rate reader (Task 1)."""
from __future__ import annotations

import numpy as np
import pytest

from training.po1_mass import roi417


def _write_lvm(path, cols=(6,), width_us=500, t_end=0.002, header_integral=None):
    """11-column .lvm: time from -0.5 ms at 1 us; given columns hold a rectangle of height 1."""
    t = np.round(np.arange(-0.0005, t_end, 1e-6), 6)
    data = np.zeros((len(t), 11))
    data[:, 0] = t
    for c in cols:
        data[(t >= 0) & (t < width_us * 1e-6), c] = 1.0
    integral = roi417.INTEGRAL_FACTOR * np.trapezoid(data[:, cols[0]], t)
    labels = ["Start1", "Start2", "S.Speed", "A/C", "\u222bKdt(mg)"]
    values = [0.0004, 0.02, 1250.0, 2e-8, integral if header_integral is None else header_integral]
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(t)):
            lab, val = (labels[i], f"{values[i]:.9g}") if i < 5 else ("", "0.000000")
            row = [f"{x:.6f}" for x in data[i, :8]] + [lab, val, f"{data[i, 10]:.6f}"]
            f.write("\t".join(row) + "\n")
    return path


def test_roi_column_finds_rect(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm"))
    assert roi417.roi_column(header, data) == 6


def test_roi_column_ambiguous_raises(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm", cols=(6, 5)))
    with pytest.raises(ValueError):
        roi417.roi_column(header, data)


def test_roi_column_none_raises(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm", header_integral=123.0))
    with pytest.raises(ValueError):
        roi417.roi_column(header, data)


def test_width_rect(tmp_path):
    p = _write_lvm(tmp_path / "a.lvm", width_us=500)
    q = _write_lvm(tmp_path / "b.lvm", width_us=500, t_end=0.0021)  # different length
    assert roi417.injection_width_us([p, q]) == pytest.approx(500, abs=2)


def test_width_for_100_interpolates(monkeypatch):
    widths = {750: 700.0, 800: 760.0}
    monkeypatch.setattr(roi417, "_folder_width", lambda p, d: widths[d])
    # 780 us lies 30/50 of the way from 750 to 800: 700 + 0.6 * 60 = 736
    assert roi417.width_for(100) == pytest.approx(736.0)


def test_width_for_200_300_use_folders(monkeypatch):
    monkeypatch.setattr(roi417, "_folder_width", lambda p, d: float(p + d))
    assert roi417.width_for(200) == 700.0
    assert roi417.width_for(300) == 750.0


# ---- Task 2: frame rules ----
from training.po1_mass import frames as fr  # noqa: E402


def test_soi_step():
    assert fr.soi_frame([1, 1.01, 0.99, 1, 5, 6]) == 4


def test_soi_none_raises():
    with pytest.raises(ValueError, match="no SOI"):
        fr.soi_frame([1, 1.01, 0.99, 1, 1.0, 1.01])


def test_i0_needs_three():
    stack = np.stack([np.full((2, 2), float(i), np.float32) for i in range(8)])
    with pytest.raises(ValueError, match="fewer than 3 I0 frames"):
        fr.i0_image(stack, 4)
    i0 = fr.i0_image(stack, 5)
    assert i0.shape == (2, 2)
    assert np.allclose(i0, 1.0)  # mean of frames 0-2


def test_tau_nan_count():
    i0 = np.full((2, 2), 100.0, np.float32)
    stack = np.array([[[100.0, 0.0], [50.0, 4000.0]]], np.float32)
    tau, n_nan = fr.tau_stack(stack, i0, sat=3000.0)
    assert tau.dtype == np.float32 and n_nan == 2
    assert tau[0, 0, 0] == pytest.approx(0.0)
    assert tau[0, 1, 0] == pytest.approx(np.log(2.0), rel=1e-6)
    assert np.isnan(tau[0, 0, 1]) and np.isnan(tau[0, 1, 1])


def test_tau_nan_when_i0_nonpositive():
    tau, n_nan = fr.tau_stack(np.full((1, 1, 2), 10.0, np.float32), np.array([[0.0, 10.0]], np.float32), sat=1e9)
    assert n_nan == 1 and np.isnan(tau[0, 0, 0]) and tau[0, 0, 1] == pytest.approx(0.0)


def test_eoi():
    assert fr.eoi_frame(10, 500) == 19


def test_exit_none_reached():
    assert fr.exit_frame([0, 0, 0], [1.0, 1.0, 1.0]) == 3


def test_exit_threshold():
    border = [0.0, 0.004, 0.006, 0.5]
    total = [1.0, 1.0, 1.0, 1.0]
    assert fr.exit_frame(border, total) == 2
    assert fr.exit_frame(border, total, start=3) == 3
    assert fr.exit_frame(border, total, thr=0.7) == 4


def test_border_mask_excludes_top():
    m = fr.border_mask((20, 30), band=5)
    assert m.dtype == bool and m.shape == (20, 30)
    assert not m[:5, 5:-5].any()  # no top band: the top is the nozzle side
    assert m[:, :5].all() and m[:, -5:].all() and m[-5:].all()
    assert not m[:-5, 5:-5].any()
