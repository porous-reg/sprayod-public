"""Main window: input form (left), results area (right), background run, export."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSplitter, QVBoxLayout, QWidget,
)

from sprayod.engine import Corrector
from sprayod.gui.form import LABELS, SCALE_CHOICES, TOOLTIPS, FormState, camera_summary, clean_path
from sprayod.gui.results import ResultsPanel
from sprayod.gui.worker import ExportWorker, Worker
from sprayod.pipeline import ExportReport, InputError, RunOutput

TYPE_FIELDS = {
    "raw": ("i0", "i0_key", "i0_frames", "dark", "dark_key", "dark_frames", "roi", "saturation"),
    "odmap": ("od_base",),
    "plvf": ("plvf_unit", "q_ext"),
}
# changing these does not change the computed result, so they keep it valid
IMAGE_FIELDS = ("images_png", "images_gif", "image_scale", "frame_rate", "time_offset_ms", "gif_fps", "gif_step")
EXPORT_ONLY = ("out_dir", "fmt", *IMAGE_FIELDS)
CAMERA = ("use_angle", "collection_angle", "focal", "fnumber", "distance", "magnification", "use_magnification")
LENS_FIELDS = ("focal", "fnumber", "use_magnification", "distance", "magnification")
STAGES = {"load": "Loading", "convert": "Converting", "correct": "Correcting", "done": "Finishing"}
R_STEP_MAX = 0.401  # the pipeline reports (0.4, "correct") before corrector.correct, whose first step is Nunes R


def progress_text(fraction: float, stage: str) -> str:
    """Status line for a pipeline progress report; names the slow first-frame R step."""
    if stage == "correct" and fraction < R_STEP_MAX:
        return "Computing R (Nunes)… / R 계산 중…"
    return f"{STAGES.get(stage, stage)}… {fraction:.0%}"


ERROR_STYLE = "color: #c62828;"
PROGRESS_MAX = 1000

_orphans: set[QThread] = set()  # threads still running after a timed-out close


def wait_for_orphans() -> None:
    """Block until threads kept alive after a timed-out close have ended."""
    for t in list(_orphans):
        t.wait()
    _orphans.clear()


class MainWindow(QMainWindow):
    run_done = Signal()  # after every run ends (success, failure or discard)
    export_done = Signal()  # after every export ends (success or failure)

    def __init__(self, corrector: Corrector | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("sprayod – multiple-scattering correction")
        self.corrector = corrector or Corrector()
        self.limits = self.corrector.domain.limits()
        self.state = FormState()
        self.last_output: RunOutput | None = None
        self.run_thread: QThread | None = None
        self._worker: Worker | None = None
        self.export_thread: QThread | None = None
        self._export_worker: ExportWorker | None = None
        self._export_path: Path | None = None
        self._generation = 0  # bumped on every input change
        self._run_generation = -1
        self._closing = False
        self._widgets: dict[str, QWidget] = {}
        self._rows: dict[str, tuple[QFormLayout, QWidget]] = {}
        self._build()
        self._update_visibility()
        self._update_camera()

    # ---------- layout ----------
    def _build(self) -> None:
        form = QWidget()
        col = QVBoxLayout(form)
        col.addWidget(self._group("Input", [
            ("input_type", "combo", ["raw", "odmap", "plvf"]),
            ("input", "path", "file+dir"), ("key", "text", None), ("frames", "text", "empty: all frames"),
            ("i0", "path", "file+dir"), ("i0_key", "text", None),
            ("i0_frames", "text", "e.g. 0:500 (empty I0 file: from the input)"),
            ("dark", "path", "file+dir"), ("dark_key", "text", None), ("dark_frames", "text", None),
            ("roi", "text", "y0:y1,x0:x1"), ("saturation", "text", None),
            ("od_base", "combo", ["", "e", "10"]),
            ("plvf_unit", "combo", ["", "mm", "um"]), ("q_ext", "text", None),
        ]))
        col.addWidget(self._group("Spray", [
            ("half_angle", "text", None), ("diameter", "text", None),
            ("wavelength", "text", None), ("n_particle", "text", None),
        ]))
        cam = self._group("Collection angle", [
            ("use_angle", "check", LABELS["use_angle"]), ("collection_angle", "text", "e.g. 1.5"),
            ("focal", "text", None), ("fnumber", "text", None),
            ("use_magnification", "check", "Use magnification instead of working distance"),
            ("distance", "text", None), ("magnification", "text", None),
        ])
        self.camera_label = QLabel(objectName="camera_label", wordWrap=True)
        cam.layout().addRow(self.camera_label)
        col.addWidget(cam)
        col.addWidget(self._group("Output", [
            ("out_dir", "path", "dir"), ("fmt", "combo", ["npz", "tif", "mat"]),
            ("images_png", "check", LABELS["images_png"]), ("images_gif", "check", LABELS["images_gif"]),
            ("image_scale", "combo", list(SCALE_CHOICES)),
            ("frame_rate", "text", "empty: frame number"), ("time_offset_ms", "text", None),
            ("gif_fps", "text", None), ("gif_step", "text", None),
        ]))
        col.addStretch(1)
        self._form_box = form

        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(form)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(form.sizeHint().width() + 24)

        self.run_button = QPushButton("Run", objectName="run_button")
        self.export_button = QPushButton("Export…", objectName="export_button", enabled=False)
        self.run_button.clicked.connect(self.start_run)
        self.export_button.clicked.connect(self._export_clicked)
        self.progress_bar = QProgressBar(objectName="progress_bar", minimum=0, maximum=PROGRESS_MAX)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.status_label = QLabel("Fill in the form, then press Run.", objectName="status_label",
                                   wordWrap=True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.export_button)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(scroll, 1)
        lv.addLayout(buttons)
        lv.addWidget(self.progress_bar)
        lv.addWidget(self.status_label)

        self.results = ResultsPanel()
        self.results.setMinimumWidth(320)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.results)
        split.setStretchFactor(1, 1)
        split.setCollapsible(0, False)
        self.setCentralWidget(split)
        self.resize(1100, 760)

    def _group(self, title: str, specs) -> QGroupBox:
        box = QGroupBox(title)
        lay = QFormLayout(box)
        for name, kind, extra in specs:
            field, editor = self._make_field(name, kind, extra)
            label = QLabel(LABELS[name]) if kind != "check" else None
            if name in TOOLTIPS:
                editor.setToolTip(TOOLTIPS[name])
                if label is not None:
                    label.setToolTip(TOOLTIPS[name])
            if label is None:
                lay.addRow(field)
            else:
                lay.addRow(label, field)
            self._rows[name] = (lay, field)
            self._widgets[name] = editor
        return box

    def _make_field(self, name: str, kind: str, extra):
        if kind == "combo":
            w = QComboBox(objectName="input_type_combo" if name == "input_type" else name)
            w.addItems(extra)
            w.setCurrentText(str(getattr(self.state, name) or ""))
            w.currentTextChanged.connect(lambda v, n=name: self._on_changed(n, v))
            return w, w
        if kind == "check":
            w = QCheckBox(extra, objectName=name)
            w.toggled.connect(lambda v, n=name: self._on_changed(n, bool(v)))
            return w, w
        w = QLineEdit(objectName=name)
        value = getattr(self.state, name)
        w.setText("" if value is None else str(value))
        if kind == "text" and extra:
            w.setPlaceholderText(extra)
        w.textChanged.connect(lambda v, n=name: self._on_changed(n, v))
        if kind != "path":
            return w, w
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(w, 1)
        if "file" in extra:
            b = QPushButton("File…")
            b.clicked.connect(lambda _=False, e=w: self._browse(e, folder=False))
            h.addWidget(b)
        b = QPushButton("Folder…")
        b.clicked.connect(lambda _=False, e=w: self._browse(e, folder=True))
        h.addWidget(b)
        return box, w

    def _browse(self, edit: QLineEdit, folder: bool) -> None:
        if folder:
            p = QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
        else:
            p, _ = QFileDialog.getOpenFileName(
                self, "Choose file", edit.text(),
                "Images, arrays and videos (*.npz *.npy *.tif *.tiff *.mat *.h5 *.hdf5 *.cine *.png *.bmp *.jpg *.jpeg);;"
                "All files (*)")
        if p:
            edit.setText(p)

    # ---------- form state ----------
    def set_field(self, name: str, value) -> None:
        """Set a form field through its widget (same path as user typing)."""
        w = self._widgets[name]
        if isinstance(w, QComboBox):
            i = w.findText("" if value is None else str(value))
            if i < 0:
                raise ValueError(f"{name}: {value!r} is not one of the choices")
            w.setCurrentIndex(i)
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        else:
            w.setText("" if value is None else str(value))

    def _on_changed(self, name: str, value) -> None:
        setattr(self.state, name, value)
        if name in ("input_type", "use_magnification", "use_angle"):
            self._update_visibility()
        if name in CAMERA:
            self._update_camera()
        if name in EXPORT_ONLY:
            return
        self._generation += 1
        if self.last_output is not None:
            self._set_status("Inputs changed. Press Run again before exporting.")
        self._set_output(None)

    def _update_visibility(self) -> None:
        for t, names in TYPE_FIELDS.items():
            for n in names:
                self._set_row_visible(n, t == self.state.input_type)
        angle = self.state.use_angle  # angle mode: only theta_c; else the lens rows
        self._set_row_visible("collection_angle", angle)
        for n in LENS_FIELDS:
            self._set_row_visible(n, not angle)
        if not angle:
            self._set_row_visible("distance", not self.state.use_magnification)
            self._set_row_visible("magnification", self.state.use_magnification)

    def _set_row_visible(self, name: str, on: bool) -> None:
        lay, field = self._rows[name]
        lay.setRowVisible(field, on)

    def _update_camera(self) -> None:
        text, ok = camera_summary(self.state, self.limits)
        self.camera_label.setText(text)
        self.camera_label.setStyleSheet("" if ok else ERROR_STYLE)

    def _effective_state(self) -> FormState:
        """The form with fields of other input types cleared (they are hidden)."""
        blank = {n: None for t, names in TYPE_FIELDS.items() if t != self.state.input_type for n in names}
        if "q_ext" in blank:
            blank["q_ext"] = "auto"
        return replace(self.state, **blank)

    def _set_output(self, out: RunOutput | None) -> None:
        self.last_output = out
        self.export_button.setEnabled(out is not None)
        if out is None:
            self.results.clear()
        else:
            self.results.show_output(out)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(ERROR_STYLE if error else "")

    def _error(self, text: str, title: str = "sprayod") -> None:
        self._set_status(text, error=True)
        QMessageBox.warning(self, title, text)

    # ---------- run ----------
    def start_run(self) -> None:
        if self.run_thread is not None or self.export_thread is not None:
            return
        try:
            params = self._effective_state().to_params()
        except InputError as e:
            self._error(str(e), "Check the inputs")
            return
        self._set_output(None)
        self._run_generation = self._generation
        self.progress_bar.setValue(0)
        self._set_status("Starting…")
        self.run_button.setEnabled(False)
        self._form_box.setEnabled(False)

        thread = QThread(self)
        worker = Worker(params, self.corrector)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.stopped.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self.run_thread, self._worker = thread, worker
        thread.start()

    def _on_progress(self, fraction: float, stage: str) -> None:
        if self._closing:
            return
        self.progress_bar.setValue(round(max(0.0, min(1.0, fraction)) * PROGRESS_MAX))
        self._set_status(progress_text(fraction, stage))

    def _on_finished(self, out: RunOutput) -> None:
        if self._closing:
            return
        if self._run_generation != self._generation:
            self._set_status("Inputs changed during the run, so the result was discarded. Press Run again.")
            return
        self._set_output(out)
        n = out.tau_meas.shape[0]
        text = (f"Done: {n} frame{'s' if n != 1 else ''}, θc = {out.camera.theta_c_deg:.3f}°, "
                f"flagged pixels {out.result.flag_fraction:.1%}. Press Export to save.")
        if out.warnings:
            text += "\nWarnings: " + "; ".join(out.warnings)
        self._set_status(text)

    def _on_failed(self, message: str) -> None:
        if self._closing:
            return
        self.progress_bar.setValue(0)
        self._error(message, "Run failed")

    def _on_thread_finished(self) -> None:
        thread, worker = self.run_thread, self._worker
        if thread is None:
            return
        thread.wait()  # finished is emitted just before the thread fully exits
        self.run_thread, self._worker = None, None
        worker.deleteLater()
        thread.deleteLater()
        if not self._closing:
            self.run_button.setEnabled(True)
            self._form_box.setEnabled(True)
            self.run_done.emit()

    # ---------- export ----------
    def _export_clicked(self) -> None:
        out = clean_path(self.state.out_dir)
        if not out:
            out = QFileDialog.getExistingDirectory(self, "Choose output folder")
            if not out:
                return
            self.set_field("out_dir", out)
        self.export_to(Path(out))

    def export_to(self, path: Path) -> bool:
        """Start saving the current result to `path` in a background thread.

        Returns at once: True if a save was started (export_done follows when
        it ends), False if there is nothing to save or a run/save is active.
        """
        if self.run_thread is not None or self.export_thread is not None:
            return False
        if self.last_output is None:
            self._error("There is no current result. Press Run first.", "Nothing to export")
            return False
        try:
            images = self.state.to_image_options()
        except InputError as e:
            self._error(str(e), "Check the image settings")
            return False
        path = Path(path)
        self._export_path = path
        self._set_status(f"Saving to {path}… (large stacks can take a minute)")
        self.run_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self._form_box.setEnabled(False)
        self.progress_bar.setRange(0, 0)  # busy indicator: the save has no progress steps

        thread = QThread(self)
        worker = ExportWorker(self.last_output, path, self.state.fmt or "npz", images)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_export_progress)
        worker.finished.connect(self._on_export_finished)
        worker.failed.connect(self._on_export_failed)
        worker.stopped.connect(thread.quit)
        thread.finished.connect(self._on_export_thread_finished)
        self.export_thread, self._export_worker = thread, worker
        thread.start()
        return True

    def _on_export_progress(self, fraction: float) -> None:
        if self._closing:
            return
        self.progress_bar.setRange(0, PROGRESS_MAX)  # the arrays are saved; images have steps
        self.progress_bar.setValue(round(max(0.0, min(1.0, fraction)) * PROGRESS_MAX))
        self._set_status(f"Writing images to {self._export_path}… {fraction:.0%}")

    def _on_export_finished(self, report: ExportReport) -> None:
        if self._closing:
            return
        text = f"Saved {len(report.files)} files to {self._export_path}"
        if report.images:
            text += f" and {len(report.images)} images to {self._export_path / 'images'}"
        if report.warnings:
            text += "\nWarnings: " + "; ".join(report.warnings)
        self._set_status(text)
        if report.not_deleted:
            QMessageBox.warning(
                self, "Old files kept",
                "These old result files in the output folder could not be deleted and may be "
                "stale:\n" + "\n".join(report.not_deleted))

    def _on_export_failed(self, message: str) -> None:
        if self._closing:
            return
        self._error(message, "Export failed")

    def _on_export_thread_finished(self) -> None:
        thread, worker = self.export_thread, self._export_worker
        if thread is None:
            return
        thread.wait()  # finished is emitted just before the thread fully exits
        self.export_thread, self._export_worker = None, None
        worker.deleteLater()
        thread.deleteLater()
        if not self._closing:
            self.progress_bar.setRange(0, PROGRESS_MAX)
            self.progress_bar.setValue(PROGRESS_MAX if self.last_output is not None else 0)
            self.run_button.setEnabled(True)
            self.export_button.setEnabled(self.last_output is not None)
            self._form_box.setEnabled(True)
            self.export_done.emit()

    # ---------- close ----------
    def closeEvent(self, event) -> None:
        self._closing = True
        saving = self.export_thread
        if saving is not None and saving.isRunning():
            # never abandon a save: wait until the staged files are moved into place
            self._set_status("Saving… the window closes when the save has ended.")
            saving.quit()  # the event loop ends as soon as the save slot returns
            saving.wait()
        thread = self.run_thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            thread.quit()
            if not thread.wait(10000):
                # compute() is inside one chunk; keep the thread alive until it returns
                thread.setParent(None)
                _orphans.add(thread)
                thread.finished.connect(lambda t=thread: _orphans.discard(t))
        super().closeEvent(event)
