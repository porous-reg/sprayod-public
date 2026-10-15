"""Background worker: runs pipeline.compute() off the GUI thread."""
from __future__ import annotations

from PySide6.QtCore import QObject, QThread, Signal, Slot

from sprayod.engine import Corrector
from sprayod.pipeline import RunParams, compute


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
