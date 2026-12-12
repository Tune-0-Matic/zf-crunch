"""Preferences: UI scale, font, default export preset, recent files."""
from __future__ import annotations

from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QPushButton, QSpinBox)

from core.export import PRESET_LABELS, PRESETS, load_user_presets
from . import theme


class PreferencesDialog(QDialog):
    def __init__(self, prefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.prefs = prefs
        self.scale = QSpinBox()
        self.scale.setRange(75, 200)
        self.scale.setSingleStep(25)
        self.scale.setSuffix(" %")
        self.scale.setValue(round(prefs.ui_scale * 100))
        self.pixel = QCheckBox("Bitmap-style font (off = plain sans-serif)")
        self.pixel.setChecked(prefs.pixel_font)
        self.preset = QComboBox()
        for k in PRESETS:
            self.preset.addItem(PRESET_LABELS[k], k)
        for name in load_user_presets():
            self.preset.addItem(f"★ {name}", name)
        self.preset.setCurrentIndex(max(0, self.preset.findData(prefs.default_preset)))
        clear = QPushButton("Clear recent files")
        clear.clicked.connect(self._clear_recent)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Apply)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(self._apply)
        form = QFormLayout(self)
        form.addRow("UI scale", self.scale)
        form.addRow("", self.pixel)
        form.addRow("Default export preset", self.preset)
        form.addRow("", clear)
        form.addRow(buttons)

    def _apply(self) -> None:
        self.prefs.ui_scale = self.scale.value() / 100
        self.prefs.pixel_font = self.pixel.isChecked()
        self.prefs.default_preset = self.preset.currentData()
        self.prefs.save()
        theme.apply(QApplication.instance(), self.prefs.ui_scale, self.prefs.pixel_font)

    def _ok(self) -> None:
        self._apply()
        self.accept()

    def _clear_recent(self) -> None:
        self.prefs.recent_files = []
        self.prefs.save()
        parent = self.parent()
        if parent is not None and hasattr(parent, "_refresh_recent"):
            parent._refresh_recent()
