"""Batch Convert: apply the current settings (and so the same palette) to many models for a consistent pack."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout)

from core.batch import convert_many
from core.export import PRESET_LABELS, PRESETS, load_user_presets, preset
from core.loader import EXTENSIONS


class _Signals(QObject):
    step = Signal(int, int, object)
    done = Signal()


class _Job(QRunnable):
    def __init__(self, paths, st, ex, out_dir, signals, dialog):
        super().__init__()
        self.args = (paths, st, ex, out_dir)
        self.signals, self.dialog = signals, dialog

    def run(self) -> None:
        convert_many(*self.args, progress=lambda i, n, item: self.signals.step.emit(i, n, item),
                     cancelled=lambda: self.dialog.cancel_requested)
        self.signals.done.emit()


class BatchDialog(QDialog):
    def __init__(self, settings, export_opts, prefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Batch Convert")
        self.settings, self.export_opts, self.prefs = copy.deepcopy(settings), export_opts, prefs
        self.cancel_requested = self.running = self.closing = False
        pal = settings.palette_name if settings.palette else f"generated per model ({settings.colors} colours)"
        info = QLabel(f"Every model is converted with the current settings.\nPalette: {pal}")
        info.setWordWrap(True)
        self.files = QListWidget()
        add, remove = QPushButton("Add files…"), QPushButton("Remove")
        add.clicked.connect(self._add)
        remove.clicked.connect(lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()])
        self.out = QLineEdit(str(Path(prefs.last_dir or Path.home()) / "zf_crunch_out"))
        browse = QPushButton("…")
        browse.clicked.connect(self._browse)
        self.preset = QComboBox()
        self.preset.addItem("Current export options", None)
        for k in PRESETS:
            self.preset.addItem(PRESET_LABELS[k], k)
        for name in load_user_presets():
            self.preset.addItem(f"★ {name}", name)
        self.bar = QProgressBar()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.run_btn = QPushButton("Convert all")
        self.run_btn.clicked.connect(self._run)
        close = QPushButton("Close")
        close.clicked.connect(self._close)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output folder"))
        out_row.addWidget(self.out, 1)
        out_row.addWidget(browse)
        pre_row = QHBoxLayout()
        pre_row.addWidget(QLabel("Export preset"))
        pre_row.addWidget(self.preset, 1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        btns.addWidget(self.run_btn)
        btns.addWidget(close)
        lay = QVBoxLayout(self)
        for x in (info, self.files):
            lay.addWidget(x)
        lay.addLayout(row)
        lay.addLayout(out_row)
        lay.addLayout(pre_row)
        lay.addWidget(self.bar)
        lay.addWidget(self.log)
        lay.addLayout(btns)
        self.resize(640, 560)
        self.pool = QThreadPool(self)
        self.signals = _Signals()
        self.signals.step.connect(self._step)
        self.signals.done.connect(self._done)

    def _add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add models", self.prefs.last_dir,
                                                "3D models (" + " ".join("*" + e for e in EXTENSIONS) + ")")
        for p in paths:
            self.files.addItem(p)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out.text())
        if d:
            self.out.setText(d)

    def _run(self) -> None:
        paths = [Path(self.files.item(i).text()) for i in range(self.files.count())]
        if not paths:
            return
        key = self.preset.currentData()
        ex = copy.deepcopy(self.export_opts) if key is None else preset(key)
        self.cancel_requested = False
        self.running = True
        self.run_btn.setEnabled(False)
        self.bar.setRange(0, len(paths))
        self.bar.setValue(0)
        self.log.clear()
        self.pool.start(_Job(paths, self.settings, ex, Path(self.out.text()), self.signals, self))

    def _step(self, i: int, n: int, item) -> None:
        self.bar.setValue(i)
        if item.ok:
            self.log.appendPlainText(f"✔ {item.source.name} → {item.output.name} "
                                     f"({item.stats['triangles']} tris, {item.stats['colors']} colours)")
            for w in item.warnings:
                self.log.appendPlainText(f"   ⚠ {w}")
        else:
            self.log.appendPlainText(f"✘ {item.source.name}: {item.message}")

    def _done(self) -> None:
        self.running = False
        self.run_btn.setEnabled(True)
        self.log.appendPlainText("Done.")
        if self.closing:
            super().reject()

    def _close(self) -> None:
        self.reject()

    def reject(self) -> None:
        """Close, Esc and the window X all cancel a running batch; the dialog closes once the current
        file finishes, and the window stays responsive meanwhile."""
        if self.running:
            self.cancel_requested = self.closing = True
            self.run_btn.setEnabled(False)
            self.log.appendPlainText("Cancelling after the current file…")
            return
        super().reject()
