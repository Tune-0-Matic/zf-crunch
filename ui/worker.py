"""Runs conversions on a background thread so the window never freezes. Latest request wins."""
from __future__ import annotations

import copy
import logging
import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from core.pipeline import convert

log = logging.getLogger(__name__)


class _Signals(QObject):
    done = Signal(int, object)  # generation, ConvertResult
    failed = Signal(int, str)
    progress = Signal(int, str, float)


class _Job(QRunnable):
    def __init__(self, gen: int, scene, settings, signals: _Signals):
        super().__init__()
        self.gen, self.scene, self.settings, self.signals = gen, scene, settings, signals

    def run(self) -> None:
        try:
            result = convert(self.scene, self.settings,
                             progress=lambda msg, frac: self.signals.progress.emit(self.gen, msg, frac))
            self.signals.done.emit(self.gen, result)
        except Exception as exc:  # reported to the UI, never raised on the worker thread
            log.error("conversion failed:\n%s", traceback.format_exc())
            self.signals.failed.emit(self.gen, str(exc) or exc.__class__.__name__)


class Converter(QObject):
    """request() debounces; one job runs at a time; a request during a job reruns once it ends."""
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str, float)

    def __init__(self, parent=None, delay_ms: int = 250):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.signals = _Signals()
        self.signals.done.connect(self._done)
        self.signals.failed.connect(self._failed)
        self.signals.progress.connect(lambda g, m, f: g == self.gen and self.progress.emit(m, f))
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(delay_ms)
        self.timer.timeout.connect(self._start)
        self.gen = 0
        self.running = False
        self.pending = False
        self.scene = None
        self.settings = None

    def request(self, scene, settings, immediate: bool = False) -> None:
        self.scene, self.settings = scene, copy.deepcopy(settings)
        if immediate:
            self.timer.stop()
            self._start()
        else:
            self.timer.start()

    def _start(self) -> None:
        if self.scene is None:
            return
        if self.running:
            self.pending = True
            return
        self.running = True
        self.pending = False
        self.gen += 1
        self.pool.start(_Job(self.gen, self.scene, self.settings, self.signals))

    def _done(self, gen: int, result) -> None:
        self.running = False
        if self.pending:
            self._start()
        elif gen == self.gen:
            self.finished.emit(result)

    def _failed(self, gen: int, msg: str) -> None:
        self.running = False
        if self.pending:
            self._start()
        elif gen == self.gen:
            self.failed.emit(msg)

    def wait(self) -> None:
        self.pool.waitForDone()
