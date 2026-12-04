"""Make the user-guide screenshots with the real GUI on examples/g2_plvf.

Usage (from the repository root, Python with sprayod[gui] installed):

    python packaging/user_docs/make_screenshots.py [--out docs/user_guide/img]

The script uses the normal Windows Qt platform plugin (a window opens for a
few seconds), because the offscreen plugin has no fonts. It writes PNG files
to docs/user_guide/img and the exported result to build/screenshot_g2_out.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "g2_plvf" / "iso_octane_G2_PLVF_4frames.npz"


def _wait(app, cond, timeout=120.0) -> None:
    t0 = time.monotonic()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.monotonic() - t0 > timeout:
            raise TimeoutError("GUI did not finish in time")
    for _ in range(20):  # let the canvas draw
        app.processEvents()
        time.sleep(0.02)


def _save(widget, path: Path) -> None:
    pix = widget.grab()
    if not pix.save(str(path), "PNG"):
        raise OSError(f"could not write {path}")
    print("wrote", path.relative_to(ROOT), f"{pix.width()}x{pix.height()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "user_guide" / "img")
    ap.add_argument("--export-dir", type=Path, default=ROOT / "build" / "screenshot_g2_out")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.export_dir.exists():
        shutil.rmtree(a.export_dir)

    from PySide6.QtWidgets import QApplication, QGroupBox

    from sprayod.gui.main_window import MainWindow, wait_for_orphans

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.resize(1280, 860)
    win.show()
    _wait(app, lambda: True)
    _save(win, a.out / "01_empty_window.png")

    groups = {g.title(): g for g in win.findChildren(QGroupBox)}

    # 1 Input
    win.set_field("input_type", "plvf")
    win.set_field("input", str(EXAMPLE))
    win.set_field("key", "plvf")
    win.set_field("plvf_unit", "mm")
    # 2 Spray
    win.set_field("half_angle", "10")
    win.set_field("diameter", "7")
    # 3 Collection angle (lens input)
    win.set_field("focal", "135")
    win.set_field("fnumber", "2.8")
    win.set_field("distance", "1230")
    # 4 Output
    win.set_field("out_dir", str(a.export_dir))
    win.set_field("fmt", "npz")
    win.set_field("images_png", True)
    win.set_field("images_gif", True)
    # no frame rate: the 4 example frames are not consecutive camera frames
    # (cells 36, 53, 86, 120), so a frame rate would give wrong time labels
    _wait(app, lambda: True)
    for title, name in (("Input", "02_input.png"), ("Spray", "03_spray.png"),
                        ("Collection angle", "04_camera.png"), ("Output", "05_output.png")):
        _save(groups[title], a.out / name)

    # collection angle outside the domain: the θc line turns red
    win.set_field("fnumber", "16")
    _wait(app, lambda: True)
    _save(groups["Collection angle"], a.out / "04b_camera_outside.png")
    win.set_field("fnumber", "2.8")

    # Run
    done = {"run": False, "export": False}
    win.run_done.connect(lambda: done.__setitem__("run", True))
    win.export_done.connect(lambda: done.__setitem__("export", True))
    win.start_run()
    _wait(app, lambda: done["run"])
    if win.last_output is None:
        raise RuntimeError("run failed: " + win.status_label.text())
    win.results.frame_slider.setValue(1)  # frame 2 of 4 (cell 53)
    _wait(app, lambda: True)
    _save(win, a.out / "06_results.png")
    _save(win.results, a.out / "07_results_panel.png")

    # Export
    win.export_to(a.export_dir)
    _wait(app, lambda: done["export"])
    _save(win, a.out / "08_export_done.png")
    print("status:", win.status_label.text())

    win.close()
    wait_for_orphans()
    return 0


if __name__ == "__main__":
    sys.exit(main())
