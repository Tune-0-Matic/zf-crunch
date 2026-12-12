"""Dialogs: Texture Import (assign missing textures by hand) and friendly error reporting."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.scene import Texture

log = logging.getLogger(__name__)

SLOT_NAMES = {"base_color_tex": "Base colour", "opacity_tex": "Opacity", "normal_tex": "Normal map",
              "metallic_tex": "Metalness", "emissive_tex": "Emission", "occlusion_tex": "Ambient occlusion"}
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.tga *.bmp *.tif *.tiff *.webp)"


class TextureImportDialog(QDialog):
    """Lists textures the model refers to but that could not be found, and lets the user pick files."""

    def __init__(self, scene, missing: list[tuple[int, str]], start_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Texture Import")
        self.scene, self.missing, self.start_dir = scene, missing, start_dir
        self.choices: dict[int, str] = {}
        intro = QLabel("These textures were not found next to the model or in nearby texture folders.\n"
                       "Pick a file for each, or skip to convert without them.")
        intro.setWordWrap(True)
        self.table = QTableWidget(len(missing), 4)
        self.table.setHorizontalHeaderLabels(["Material", "Channel", "Looked for", "File"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for row, (mi, slot) in enumerate(missing):
            mat = scene.materials[mi]
            tex = getattr(mat, slot)
            ref = Path(tex.path or tex.name or "?").name
            for col, text in enumerate((mat.name, SLOT_NAMES.get(slot, slot), ref)):
                self.table.setItem(row, col, QTableWidgetItem(text))
            btn = QPushButton("Browse…")
            btn.clicked.connect(lambda _c=False, r=row: self._browse(r))
            self.table.setCellWidget(row, 3, btn)
        buttons = QDialogButtonBox()
        buttons.addButton("Apply", QDialogButtonBox.AcceptRole)
        buttons.addButton("Skip", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.table)
        lay.addWidget(buttons)
        self.resize(720, 320)

    def _browse(self, row: int) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose texture", self.start_dir, IMAGE_FILTER)
        if path:
            self.choices[row] = path
            self.start_dir = str(Path(path).parent)
            btn = self.table.cellWidget(row, 3)
            btn.setText(Path(path).name)

    def apply(self) -> int:
        """Assign chosen files to the materials. Returns how many were set."""
        for row, path in self.choices.items():
            mi, slot = self.missing[row]
            setattr(self.scene.materials[mi], slot, Texture(path=path, name=Path(path).name))
        return len(self.choices)


def show_error(parent: QWidget | None, title: str, message: str, detail: str = "") -> None:
    """A friendly message box; technical detail is behind 'Show Details'."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(title)
    box.setText(message)
    if detail:
        box.setDetailedText(detail)
    box.exec()
