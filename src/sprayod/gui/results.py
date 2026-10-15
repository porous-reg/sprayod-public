"""Results panel: measured vs corrected image, histogram, correction curve, flags."""
from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")  # no-op if already set; keeps this module usable on its own
import numpy as np  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget  # noqa: E402

from sprayod.pipeline import RunOutput  # noqa: E402

TAU_RANGE = (0.0, 8.0)  # fixed colour scale, display only
MEAS_COLOR, TRUE_COLOR = "#1f77b4", "#d62728"


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._out: RunOutput | None = None
        self.measured_image = self.corrected_image = None
        self.curve_line = None
        self.frames_lines: list = []

        self.summary_label = QLabel("", objectName="summary_label", wordWrap=True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.frame_slider = QSlider(Qt.Horizontal, objectName="frame_slider")
        self.frame_text = QLabel("")
        self.frame_slider.valueChanged.connect(self._on_frame)
        self._slider_row = QWidget()
        row = QHBoxLayout(self._slider_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Frame"))
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.frame_text)
        self.figure = Figure(figsize=(7, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(320, 300)

        lay = QVBoxLayout(self)
        lay.addWidget(self.summary_label)
        lay.addWidget(self._slider_row)
        lay.addWidget(self.canvas, 1)
        self.clear()

    # ---------- public ----------
    def current_frame(self) -> int:
        return self.frame_slider.value()

    def clear(self) -> None:
        self._out = None
        self.measured_image = self.corrected_image = self.curve_line = None
        self.frames_lines = []
        self.figure.clear()
        self.canvas.draw_idle()
        self.summary_label.setText("")
        self._slider_row.hide()

    def show_output(self, out: RunOutput) -> None:
        self.clear()
        self._out = out
        r = out.result
        self.summary_label.setText("\n".join([f"Flagged: {r.flag_fraction:.2%}", *out.warnings]))
        roi_mode = out.tau_meas.ndim == 1
        self._draw_static(out, roi_mode)
        if roi_mode:
            self._draw_frames(out)
        else:
            n = out.tau_meas.shape[0]
            first = int(np.argmax(np.nanmean(out.tau_meas.reshape(n, -1), axis=1)))
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, n - 1)
            self.frame_slider.setValue(first)
            self.frame_slider.blockSignals(False)
            self._slider_row.show()
            self._draw_images(first)
            self.figure.colorbar(self.corrected_image, ax=[self._ax_meas, self._ax_true],
                                 shrink=0.8, label="τ")
        self.canvas.draw_idle()

    # ---------- drawing ----------
    def _draw_static(self, out: RunOutput, roi_mode: bool) -> None:
        gs = self.figure.add_gridspec(2, 2)
        self._ax_meas = self.figure.add_subplot(gs[0, 0])
        self._ax_true = self.figure.add_subplot(gs[0, 1])
        ax_hist = self.figure.add_subplot(gs[1, 0])
        ax_curve = self.figure.add_subplot(gs[1, 1])
        if roi_mode:  # one axes over frames replaces the two images
            self._ax_meas.remove()
            self._ax_true.remove()
            self._ax_frames = self.figure.add_subplot(gs[0, :])

        meas = np.ravel(out.tau_meas)
        true = np.ravel(out.result.tau_true)
        meas, true = meas[np.isfinite(meas)], true[np.isfinite(true)]
        both = np.concatenate([meas, true])
        if both.size:
            bins = np.linspace(both.min(), max(both.max(), both.min() + 1e-6), 41)
            ax_hist.hist(meas, bins=bins, alpha=0.6, color=MEAS_COLOR, label="measured")
            ax_hist.hist(true, bins=bins, alpha=0.6, color=TRUE_COLOR, label="corrected")
            ax_hist.legend()
        ax_hist.set(xlabel="τ", ylabel="count", title="Histogram")

        r = out.result
        (self.curve_line,) = ax_curve.plot(r.curve_od, r.curve_true, color=TRUE_COLOR, label="correction")
        hi = float(np.nanmax([np.max(r.curve_od), np.max(r.curve_true)]))
        ax_curve.plot([0, hi], [0, hi], "--", color="gray", label="identity")
        ax_curve.set(xlabel="measured τ", ylabel="corrected τ", title="Correction curve")
        ax_curve.legend()

    def _draw_frames(self, out: RunOutput) -> None:
        ax = self._ax_frames
        x = np.arange(out.tau_meas.shape[0])
        self.frames_lines = [
            ax.plot(x, out.tau_meas, "o-", color=MEAS_COLOR, label="measured")[0],
            ax.plot(x, out.result.tau_true, "o-", color=TRUE_COLOR, label="corrected")[0],
        ]
        ax.set(xlabel="frame", ylabel="τ (ROI)", title="τ per frame")
        ax.legend()

    def _draw_images(self, k: int) -> None:
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("magenta")  # NaN pixels
        out = self._out
        for ax, data, title, attr in (
            (self._ax_meas, out.tau_meas[k], "Measured τ", "measured_image"),
            (self._ax_true, out.result.tau_true[k], "Corrected τ", "corrected_image"),
        ):
            img = getattr(self, attr)
            if img is None:
                img = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=TAU_RANGE[0], vmax=TAU_RANGE[1])
                setattr(self, attr, img)
                ax.set_title(f"{title} (display only, scale 0–8)", fontsize=9)
                ax.axis("off")
            else:
                img.set_data(np.ma.masked_invalid(data))
        self.frame_text.setText(f"{k + 1}/{out.tau_meas.shape[0]}")

    def _on_frame(self, k: int) -> None:
        if self._out is not None and self.measured_image is not None:
            self._draw_images(k)
            self.canvas.draw_idle()
