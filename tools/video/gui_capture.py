"""Drive the real sprayod GUI and record the demo: window images + a timeline.

Run by make_video.py in its own process (Qt must not share the process with the
Agg renderers):

    python tools/video/gui_capture.py OUT_DIR

Uses the normal Windows Qt platform plugin (a window opens for about a minute;
the offscreen plugin has no fonts) with QT_SCALE_FACTOR=2, so the images are
2560x1720 px for a 1280x860 window. Every field is filled with real key events
(QTest), Run and Export are real button clicks, and the progress and status
states are grabbed from the real run. The working folder is the repository
root, so the input path is examples/g2_plvf/... and the export goes to g2_out
(removed after the capture). Writes OUT_DIR/snap_NNN.png and OUT_DIR/timeline.json.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["QT_SCALE_FACTOR"] = "2"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from subtitles import DEMO_STEPS  # noqa: E402

INPUT = "examples\\g2_plvf\\iso_octane_G2_PLVF_4frames.npz"
OUT_REL = "g2_out"
VIEW_W, VIEW_H = 1840, 800  # the camera fits targets in this box (keeps the subtitle bar free)


class Recorder:
    def __init__(self, app, win, out: Path):
        from PySide6.QtCore import QPoint
        self.QPoint = QPoint
        self.app, self.win, self.out = app, win, out
        self.dpr = win.devicePixelRatioF()
        self.t = 0.0
        self.images: list[list] = []   # [t, file]
        self.cursor: list[list] = [[0.0, 1500.0, 1250.0]]  # [t, x, y] physical px
        self.camera: list[list] = []   # [t, cx, cy, s]
        self.clicks: list[list] = []   # [t, x, y]
        self.cam = None
        self.n = 0
        self.steps = {name: (a, b) for name, a, b in DEMO_STEPS}

    # ----- Qt helpers -----
    def pump(self, n=12):
        for _ in range(n):
            self.app.processEvents()
            time.sleep(0.01)

    def win_pos(self, widget, point=None):
        """Physical window position of a point of `widget` (default: centre)."""
        p = point if point is not None else widget.rect().center()
        q = widget.mapTo(self.win, p)
        return [q.x() * self.dpr, q.y() * self.dpr]

    def rect(self, widget, pad=10):
        tl = widget.mapTo(self.win, self.QPoint(0, 0))
        return [(tl.x() - pad) * self.dpr, (tl.y() - pad) * self.dpr,
                (tl.x() + widget.width() + pad) * self.dpr, (tl.y() + widget.height() + pad) * self.dpr]

    def global_to_win(self, gp):
        o = self.win.mapToGlobal(self.QPoint(0, 0))
        return [(gp.x() - o.x()) * self.dpr, (gp.y() - o.y()) * self.dpr]

    def snap(self):
        from PySide6.QtGui import QPainter
        self.pump()
        img = self.win.grab().toImage()
        o = self.win.mapToGlobal(self.QPoint(0, 0))
        overlays = [w for w in self.app.topLevelWidgets()
                    if w.isVisible() and w.metaObject().className() in ("QTipLabel", "QComboBoxPrivateContainer")]
        if overlays:
            p = QPainter(img)
            for w in overlays:
                g = w.geometry()
                p.drawPixmap(self.QPoint(g.x() - o.x(), g.y() - o.y()), w.grab())
            p.end()
        name = f"snap_{self.n:03d}.png"
        self.n += 1
        if not img.save(str(self.out / name), "PNG", 50):
            raise OSError(f"could not write {self.out / name}")
        self.images.append([round(self.t, 4), name])

    # ----- timeline -----
    def wait(self, d):
        self.t += d

    def until(self, step):
        end = self.steps[step][1]
        if self.t > end + 1e-6:
            raise RuntimeError(f"step {step} is too long: {self.t:.2f} s > {end:.2f} s")
        self.t = end

    def start(self, step):
        a = self.steps[step][0]
        if self.t > a + 1e-6:
            raise RuntimeError(f"step {step} starts late: {self.t:.2f} > {a:.2f}")
        self.t = a

    def cam_to(self, r, d=0.9, smax=1.35):
        x0, y0, x1, y1 = r
        s = min(VIEW_W / (x1 - x0), VIEW_H / (y1 - y0), smax)
        new = [(x0 + x1) / 2, (y0 + y1) / 2, s]
        if self.cam is not None:
            self.camera.append([round(self.t, 4), *self.cam])
        self.camera.append([round(self.t + d, 4), *new])
        self.cam = new

    def move(self, pos, d=0.5):
        last = self.cursor[-1]
        self.cursor.append([round(self.t, 4), last[1], last[2]])
        self.cursor.append([round(self.t + d, 4), *pos])
        self.t += d

    def click(self):
        x, y = self.cursor[-1][1:]
        self.clicks.append([round(self.t, 4), x, y])
        self.wait(0.12)

    def type_into(self, name, text, cps=12.0):
        from PySide6.QtTest import QTest
        w = self.win._widgets[name]
        self.move(self.win_pos(w, self.QPoint(min(60, w.width() // 4), w.height() // 2)), 0.5)
        self.click()
        w.setFocus()
        self.snap()
        for ch in text:
            QTest.keyClick(w, ch)
            self.wait(1.0 / cps)
            self.snap()

    def pick(self, name, value):
        """Open a combo popup, move to the item, choose it."""
        c = self.win._widgets[name]
        self.move(self.win_pos(c), 0.6)
        self.click()
        c.showPopup()
        self.pump(30)
        self.snap()
        self.wait(0.45)
        view = c.view()
        i = c.findText(value)
        r = view.visualRect(view.model().index(i, 0))
        self.move(self.global_to_win(view.viewport().mapToGlobal(r.center())), 0.45)
        self.click()
        c.setCurrentIndex(i)
        c.hidePopup()
        self.pump(20)
        self.snap()

    def save(self, extra):
        data = {"size": [self.win.width() * self.dpr, self.win.height() * self.dpr],
                "images": self.images, "cursor": self.cursor, "camera": self.camera,
                "clicks": self.clicks, "duration": self.t, **extra}
        (self.out / "timeline.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    export_dir = ROOT / OUT_REL
    if export_dir.exists():
        raise SystemExit(f"{export_dir} exists; move it away first (the capture exports there)")

    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication, QGroupBox, QStyle, QStyleOptionSlider, QToolTip

    from sprayod.gui.main_window import MainWindow, wait_for_orphans

    app = QApplication.instance() or QApplication(sys.argv[:1])
    # the Korean system UI font draws a backslash as a won sign; use Segoe UI (display only)
    f = app.font()
    f.setFamily("Segoe UI")
    app.setFont(f)
    win = MainWindow()
    win.resize(1280, 860)
    win.show()
    win.raise_()
    win.activateWindow()
    r = Recorder(app, win, out)
    r.pump(40)
    groups = {g.title(): g for g in win.findChildren(QGroupBox)}
    done = {"run": False, "export": False}
    win.run_done.connect(lambda: done.__setitem__("run", True))
    win.export_done.connect(lambda: done.__setitem__("export", True))

    # open
    r.start("open")
    ww, wh = win.width() * r.dpr, win.height() * r.dpr
    r.cam = [ww / 2, wh / 2, min(VIEW_W / ww, VIEW_H / wh)]
    r.camera.append([0.0, *r.cam])
    r.snap()
    r.until("open")

    # input type
    r.start("type")
    r.cam_to(r.rect(groups["Input"], 14))
    r.wait(0.3)
    r.pick("input_type", "plvf")
    r.until("type")

    r.start("file")
    r.type_into("input", INPUT, cps=24)
    r.until("file")

    r.start("key")
    r.type_into("key", "plvf", cps=9)
    r.wait(0.2)
    r.pick("plvf_unit", "mm")
    r.until("key")

    # spray
    r.start("half")
    r.cam_to(r.rect(groups["Spray"], 14), smax=1.25)
    ha = win._widgets["half_angle"]
    r.move(r.win_pos(ha, QPoint(70, ha.height() // 2)), 0.8)
    r.wait(0.15)
    QToolTip.showText(ha.mapToGlobal(QPoint(70, ha.height() + 6)), ha.toolTip(), ha)
    r.pump(30)
    r.snap()
    r.wait(1.7)
    QToolTip.hideText()
    r.pump(20)
    r.type_into("half_angle", "10", cps=7)
    r.until("half")

    r.start("diam")
    r.type_into("diameter", "7", cps=7)
    r.until("diam")

    # collection angle (lens input)
    r.start("camera")
    r.cam_to(r.rect(groups["Collection angle"], 14), smax=1.25)
    for name, val in (("focal", "135"), ("fnumber", "2.8"), ("distance", "1230")):
        r.type_into(name, val, cps=8)
        r.wait(0.25)
    camera_text = win.camera_label.text()
    r.until("camera")

    # output
    r.start("output")
    r.cam_to(r.rect(groups["Output"], 14), smax=1.25)
    r.type_into("out_dir", OUT_REL, cps=10)
    for name in ("images_png", "images_gif"):
        cb = win._widgets[name]
        r.move(r.win_pos(cb, QPoint(12, cb.height() // 2)), 0.5)
        r.click()
        cb.click()
        r.snap()
        r.wait(0.2)
    r.until("output")

    # run
    r.start("run")
    left = win.run_button.parentWidget()
    tl = win.run_button.mapTo(win, QPoint(0, 0))
    bottom_rect = [0, (tl.y() - 140) * r.dpr, left.width() * r.dpr, win.height() * r.dpr]
    r.cam_to(bottom_rect, 0.8, smax=1.3)
    r.move(r.win_pos(win.run_button), 0.8)
    r.click()

    def on_progress(*_):
        r.snap()
        r.wait(0.3)
    win.run_button.click()
    win._worker.progress.connect(on_progress)
    t0 = time.monotonic()
    while not done["run"]:
        app.processEvents()
        time.sleep(0.005)
    run_seconds = time.monotonic() - t0
    if win.last_output is None:
        raise RuntimeError("run failed: " + win.status_label.text())
    r.pump(40)
    r.snap()
    run_status = win.status_label.text()
    r.until("run")

    # results: slider through the frames
    r.start("slider")
    sl = win.results.frame_slider
    canvas = win.results.canvas
    top = sl.mapTo(win, QPoint(0, 0))
    ctl = canvas.mapTo(win, QPoint(0, 0))
    r.cam_to([ctl.x() * r.dpr - 20, (top.y() - 36) * r.dpr, (ctl.x() + canvas.width()) * r.dpr + 20,
              (ctl.y() + canvas.height() * 0.55) * r.dpr], 0.9, smax=1.4)

    def handle(k):
        opt = QStyleOptionSlider()
        sl.initStyleOption(opt)
        opt.sliderPosition = opt.sliderValue = k
        g = sl.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, sl)
        return r.win_pos(sl, g.center())
    first = sl.value()  # the GUI starts at the frame with the largest mean tau
    r.move(handle(first), 0.7)
    r.click()
    frames_seen = [first]
    for k in [0, *range(1, sl.maximum() + 1)]:  # to frame 1, then through all frames
        if k == sl.value():
            continue
        r.move(handle(k), 0.5)
        sl.setValue(k)
        r.pump(20)
        r.snap()
        frames_seen.append(k)
        r.wait(0.2)
    r.until("slider")

    # export
    r.start("export")
    r.cam_to(bottom_rect, 0.8, smax=1.3)
    r.move(r.win_pos(win.export_button), 0.8)
    r.click()
    win.export_button.click()
    r.pump(5)
    r.snap()
    r.wait(0.3)
    if win._export_worker is not None:
        win._export_worker.progress.connect(lambda *_: (r.snap(), r.wait(0.15)))
    while not done["export"]:
        app.processEvents()
        time.sleep(0.005)
    r.pump(30)
    r.snap()
    export_status = win.status_label.text()
    r.until("export")

    r.save({"camera_label": camera_text, "run_status": run_status, "export_status": export_status,
            "run_seconds": run_seconds, "frames_seen": frames_seen,
            "flag_fraction": win.last_output.result.flag_fraction,
            "collection_half_angle_deg": win.last_output.camera.theta_c_deg})
    print("run status:", run_status)
    print("export status:", export_status)
    win.close()
    wait_for_orphans()
    shutil.rmtree(export_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
