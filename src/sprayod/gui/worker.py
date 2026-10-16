"""Background workers: run pipeline.compute() and pipeline.export() off the GUI thread."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot

from sprayod.engine import Corrector
from sprayod.images import ImageOptions
from sprayod.pipeline import RunOutput, RunParams, compute, export


class _Cancelled(Exception):
    pass


class Worker(QObject):
    """Create with RunParams, move to a QThread, connect thread.started -> run.

    Emits exactly one of finished(RunOutput) / failed(str), unless the thread
    was asked to stop; then `stopped` is emitted alone. `stopped` is always
    emitted last, so it can be connected to QThread.quit.
    """

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, params: RunParams, corrector: Corrector | None = None):
        super().__init__()
        self.params = params
        self.corrector = corrector

    def _interrupted(self) -> bool:
        return QThread.currentThread().isInterruptionRequested()

    def _report(self, fraction: float, stage: str) -> None:
        # compute() calls this between stages and chunks: the only safe cancel points
        if self._interrupted():
            raise _Cancelled
        self.progress.emit(float(fraction), stage)

    @Slot()
    def run(self) -> None:
        try:
            out = compute(self.params, progress=self._report, corrector=self.corrector)
        except _Cancelled:
            pass
        except KeyError as e:
            self.failed.emit(f"Dataset key not found: {e.args[0] if e.args else e}")
        except OSError as e:
            self.failed.emit(f"File error: {e}")
        except ValueError as e:  # InputError, DomainError
            self.failed.emit(str(e))
        except Exception as e:  # noqa: BLE001 - never let a worker exception vanish
            self.failed.emit(f"Unexpected error ({type(e).__name__}): {e}")
        else:
            if not self._interrupted():
                self.finished.emit(out)
        finally:
            self.stopped.emit()


class ExportWorker(QObject):
    """Create with a RunOutput, move to a QThread, connect thread.started -> run.

    Emits exactly one of finished(ExportReport) / failed(str), then `stopped`
    (connect it to QThread.quit). There is no cancel: save_result stages files
    under temp names, so a save is always allowed to end. `progress(float)`
    reports the image fraction 0-1 when images are written.
    """

    progress = Signal(float)
    finished = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, output: RunOutput, out_dir: Path, fmt: str, images: ImageOptions | None = None):
        super().__init__()
        self.output = output
        self.out_dir = Path(out_dir)
        self.fmt = fmt
        self.images = images

    @Slot()
    def run(self) -> None:
        try:
            report = export(self.output, self.out_dir, self.fmt, images=self.images,
                            progress=lambda f: self.progress.emit(float(f)))
        except (OSError, ValueError) as e:
            self.failed.emit(f"Export failed: {e}")
        except Exception as e:  # noqa: BLE001 - never let a worker exception vanish
            self.failed.emit(f"Unexpected error during export: {e}")
        else:
            self.finished.emit(report)
        finally:
            self.stopped.emit()
