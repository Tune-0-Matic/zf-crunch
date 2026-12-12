"""Palette editor: swatch grid, hex/RGB editing, add/remove/reorder, load, save as .gpl, undo/redo."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QColorDialog, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from core.palettes import load_palette, save_gpl, to_array, to_hex
from .dialogs import show_error


class _Edit(QUndoCommand):
    def __init__(self, ed: "PaletteEditor", before: list, after: list, text: str):
        super().__init__(text)
        self.ed, self.before, self.after = ed, before, after

    def redo(self) -> None:
        self.ed._set_colors(self.after)

    def undo(self) -> None:
        self.ed._set_colors(self.before)


class _Grid(QWidget):
    CELL = 22

    def __init__(self, ed: "PaletteEditor"):
        super().__init__()
        self.ed = ed
        self.setMinimumSize(16 * self.CELL + 4, 4 * self.CELL)

    def sizeHint(self) -> QSize:
        rows = max(1, -(-len(self.ed.colors) // 16))
        return QSize(16 * self.CELL + 4, rows * self.CELL + 4)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        for i, h in enumerate(self.ed.colors):
            x, y = (i % 16) * self.CELL + 2, (i // 16) * self.CELL + 2
            p.fillRect(x, y, self.CELL - 2, self.CELL - 2, QColor(h))
            if i == self.ed.current:
                p.setPen(QColor("#FF6A00"))
                p.drawRect(x - 1, y - 1, self.CELL - 1, self.CELL - 1)
                p.setPen(QColor("#000000"))
                p.drawRect(x, y, self.CELL - 3, self.CELL - 3)
        p.end()

    def mousePressEvent(self, e) -> None:
        i = int(e.position().y() // self.CELL) * 16 + int(e.position().x() // self.CELL)
        if 0 <= i < len(self.ed.colors):
            self.ed.select(i)

    def mouseDoubleClickEvent(self, e) -> None:
        self.ed.pick()


class PaletteEditor(QDialog):
    def __init__(self, hexes: list[str], name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Palette Editor")
        self.colors: list[str] = [h.lower() for h in hexes] or ["#000000", "#ffffff"]
        self.current = 0
        self.stack = QUndoStack(self)
        self.name = QLineEdit(name)
        self.grid = _Grid(self)
        self.hex = QLineEdit()
        self.hex.setInputMask(r"\#HHHHHH")
        self.hex.editingFinished.connect(self._hex_edited)
        self.rgb = [QSpinBox() for _ in range(3)]
        for s in self.rgb:
            s.setRange(0, 255)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._rgb_edited)
        rgb_row = QHBoxLayout()
        for s in self.rgb:
            rgb_row.addWidget(s)
        buttons = QHBoxLayout()
        for text, fn in (("Add", self.add), ("Remove", self.remove), ("◀", lambda: self.move(-1)),
                         ("▶", lambda: self.move(1)), ("Pick…", self.pick), ("Load…", self.load),
                         ("Save .gpl…", self.save), ("Undo", self.stack.undo), ("Redo", self.stack.redo)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            buttons.addWidget(b)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.stack.undo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self.stack.redo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.stack.redo)
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Hex", self.hex)
        form.addRow("R G B", rgb_row)
        ok = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok.accepted.connect(self.accept)
        ok.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.grid)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(ok)
        self.select(0)

    # ------------------------------------------------------------------ state
    def _set_colors(self, colors: list[str]) -> None:
        self.colors = list(colors)
        self.current = min(self.current, len(self.colors) - 1)
        self.grid.updateGeometry()
        self.select(self.current)

    def _change(self, new: list[str], text: str) -> None:
        if new != self.colors:
            self.stack.push(_Edit(self, list(self.colors), new, text))

    def select(self, i: int) -> None:
        self.current = i
        h = self.colors[i]
        self.hex.setText(h)
        c = QColor(h)
        for s, v in zip(self.rgb, (c.red(), c.green(), c.blue())):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self.grid.update()

    def _replace(self, h: str) -> None:
        new = list(self.colors)
        new[self.current] = h.lower()
        self._change(new, "Edit colour")

    def _hex_edited(self) -> None:
        t = self.hex.text()
        if len(t) == 7:
            self._replace(t)

    def _rgb_edited(self) -> None:
        self._replace("#%02x%02x%02x" % tuple(s.value() for s in self.rgb))

    def add(self) -> None:
        if len(self.colors) >= 256:
            return
        new = list(self.colors)
        new.insert(self.current + 1, self.colors[self.current])
        self._change(new, "Add colour")
        self.select(self.current + 1)

    def remove(self) -> None:
        if len(self.colors) <= 2:
            return
        new = list(self.colors)
        del new[self.current]
        self._change(new, "Remove colour")

    def move(self, d: int) -> None:
        j = self.current + d
        if 0 <= j < len(self.colors):
            new = list(self.colors)
            new[self.current], new[j] = new[j], new[self.current]
            self._change(new, "Move colour")
            self.select(j)

    def pick(self) -> None:
        c = QColorDialog.getColor(QColor(self.colors[self.current]), self, "Pick colour")
        if c.isValid():
            self._replace(c.name())

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load palette", "",
                                              "Palettes (*.gpl *.pal *.act *.hex *.txt *.png *.bmp *.gif)")
        if path:
            try:
                name, cols = load_palette(path)
            except (ValueError, OSError) as exc:
                show_error(self, "Cannot read palette", str(exc))
                return
            self.name.setText(name)
            self._change(to_hex(cols), "Load palette")

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save palette", self.name.text() + ".gpl", "GIMP palette (*.gpl)")
        if path:
            try:
                save_gpl(path, self.name.text(), to_array(self.colors))
            except OSError as exc:
                show_error(self, "Cannot save palette", str(exc))

    def result_palette(self) -> tuple[str, list[str]]:
        return self.name.text() or "Custom", list(self.colors)
