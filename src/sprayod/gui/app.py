"""GUI entry point: `sprayod-gui` or `python -m sprayod.gui`."""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from sprayod.gui.main_window import MainWindow, wait_for_orphans

    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    win = MainWindow()
    win.show()
    code = app.exec()
    wait_for_orphans()  # a QThread must not be destroyed while running
    return code
