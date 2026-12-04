"""GUI entry point: `sprayod-gui` or `python -m sprayod.gui`.

`sprayod-gui --self-test OUT_DIR` runs a headless check (no window) and
writes OUT_DIR/selftest.json. Exit code 0: result equals the reference;
1: error (OUT_DIR/selftest_error.txt); 2: usage; 3: result differs from the reference.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


def _self_test(args: list[str]) -> int:
    i = args.index("--self-test")
    if i + 1 >= len(args) or args[i + 1].startswith("-"):
        _log("usage: sprayod-gui --self-test OUT_DIR")
        return 2
    out = Path(args[i + 1])
    try:
        from sprayod.gui.selftest import run

        res = run(out)
    except Exception:  # the windowed exe has no console: keep the error in a file
        out.mkdir(parents=True, exist_ok=True)
        (out / "selftest_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        _log(traceback.format_exc())
        return 1
    if not res["ok"]:
        _log(f"self-test MISMATCH: tau_true_sha256={res['tau_true_sha256']} "
             f"(reference {res['reference_tau_sha256']}), max drift {res['max_abs_drift']:.3g}")
        return 3
    _log(f"self-test OK: tau_true_sha256={res['tau_true_sha256']}")
    return 0


def _log(text: str) -> None:
    if sys.stdout is not None:  # None in a windowed (console=False) exe
        print(text, file=sys.stdout)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if "--self-test" in argv[1:]:
        return _self_test(list(argv[1:]))

    from PySide6.QtWidgets import QApplication

    from sprayod.gui.main_window import MainWindow, wait_for_orphans

    app = QApplication.instance() or QApplication(argv)
    win = MainWindow()
    win.show()
    code = app.exec()
    wait_for_orphans()  # a QThread must not be destroyed while running
    return code
