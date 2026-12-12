"""Export dialog: format, engine preset, axes/units, texture output, welding, pivots, animation keys."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from core.export import (PRESET_LABELS, PRESETS, ExportOptions, delete_user_preset, export, load_user_presets,
                         preset, save_user_preset)
from .dialogs import show_error

FORMATS = [("glb", "GLB (binary glTF)"), ("gltf", "glTF (+ .bin + .png)"), ("obj", "OBJ (+ .mtl + .png)"),
           ("fbx", "FBX (binary)")]
PIVOTS = [("original", "Original"), ("bounds_center", "Bounds centre"), ("bottom_center", "Bottom centre"),
          ("custom", "Custom")]


class ExportDialog(QDialog):
    def __init__(self, opts: ExportOptions, result, source_path: str, prefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.result, self.source_path, self.prefs = result, source_path, prefs
        self.opts = copy.deepcopy(opts)
        self.preset_box = QComboBox()
        self._fill_presets()
        self.preset_box.activated.connect(self._preset_chosen)
        save_p = QPushButton("Save preset…")
        save_p.clicked.connect(self._save_preset)
        del_p = QPushButton("Delete preset")
        del_p.clicked.connect(self._delete_preset)
        top = QHBoxLayout()
        top.addWidget(QLabel("Preset"))
        top.addWidget(self.preset_box, 1)
        top.addWidget(save_p)
        top.addWidget(del_p)

        self.fmt = _combo(FORMATS)
        self.up = _combo([("y", "Y up"), ("z", "Z up")])
        self.scale = _spin(0.0001, 10000, 4)
        self.unit = _spin(0.01, 1000, 2)
        self.tex = _combo([("indexed", "Indexed PNG (palettised)"), ("rgba", "RGBA PNG")])
        self.flt = _combo([("nearest", "Nearest"), ("linear", "Linear")])
        self.weld = QCheckBox("Weld vertices (keeps UV seams)")
        self.sep = QCheckBox("Keep meshes separate")
        self.pivot = _combo(PIVOTS)
        self.cx, self.cy, self.cz = (_spin(-1e5, 1e5, 3) for _ in range(3))
        self.keyred = QCheckBox("Reduce animation keys")
        self.keytol = _spin(0.00001, 1.0, 5)
        self.fps = _spin(0, 120, 1)
        self.unity = QCheckBox("Unity import helper script")
        self.godot = QCheckBox("Godot import helper script")
        form = QFormLayout()
        form.addRow("Format", self.fmt)
        form.addRow("Up axis", self.up)
        form.addRow("Scale (file units per metre)", self.scale)
        form.addRow("FBX unit (cm per unit)", self.unit)
        form.addRow("Texture", self.tex)
        form.addRow("Filtering hint", self.flt)
        form.addRow("", self.weld)
        form.addRow("", self.sep)
        form.addRow("Pivot", self.pivot)
        custom = QHBoxLayout()
        for s in (self.cx, self.cy, self.cz):
            custom.addWidget(s)
        form.addRow("Custom pivot", custom)
        form.addRow("", self.keyred)
        form.addRow("Key tolerance", self.keytol)
        form.addRow("Resample fps (0 = off)", self.fps)
        form.addRow("", self.unity)
        form.addRow("", self.godot)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Piece", "Pivot"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        pieces = QGroupBox("Per-piece pivots (Keep meshes separate)")
        QVBoxLayout(pieces).addWidget(self.table)
        self.warn = QLabel("")
        self.warn.setObjectName("warn")
        self.warn.setWordWrap(True)

        buttons = QDialogButtonBox()
        self.export_btn = buttons.addButton("Export…", QDialogButtonBox.AcceptRole)
        buttons.addButton(QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._export)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        body = QHBoxLayout()
        body.addLayout(form, 1)
        body.addWidget(pieces, 1)
        lay.addLayout(body)
        lay.addWidget(self.warn)
        lay.addWidget(buttons)
        self._load(self.opts)
        for w in (self.fmt, self.pivot):
            w.currentIndexChanged.connect(self._refresh)
        for w in (self.sep, self.keyred):
            w.toggled.connect(self._refresh)
        self.resize(900, 520)

    # ------------------------------------------------------------------ presets
    def _fill_presets(self) -> None:
        self.preset_box.clear()
        for k in PRESETS:
            self.preset_box.addItem(PRESET_LABELS[k], k)
        for name in load_user_presets():
            self.preset_box.addItem(f"★ {name}", name)

    def _preset_chosen(self, i: int) -> None:
        try:
            self._load(preset(self.preset_box.itemData(i)))
        except ValueError as exc:
            show_error(self, "Preset", str(exc))

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
        if ok and name.strip():
            if name.strip().lower() in PRESETS:
                show_error(self, "Save preset", "That name belongs to a built-in preset.")
                return
            save_user_preset(name.strip(), self.options())
            self._fill_presets()
            self.preset_box.setCurrentIndex(self.preset_box.findData(name.strip()))

    def _delete_preset(self) -> None:
        name = self.preset_box.currentData()
        if name in PRESETS:
            show_error(self, "Delete preset", "Built-in presets cannot be deleted.")
            return
        delete_user_preset(name)
        self._fill_presets()

    # ------------------------------------------------------------------ fields
    def _load(self, o: ExportOptions) -> None:
        self.opts = copy.deepcopy(o)
        _set(self.fmt, o.format)
        _set(self.up, o.up_axis)
        self.scale.setValue(o.scale)
        self.unit.setValue(o.fbx_unit_cm)
        _set(self.tex, o.texture)
        _set(self.flt, o.filtering)
        self.weld.setChecked(o.weld)
        self.sep.setChecked(o.keep_separate)
        _set(self.pivot, o.pivot)
        for s, v in zip((self.cx, self.cy, self.cz), o.custom_pivot):
            s.setValue(v)
        self.keyred.setChecked(o.key_reduce)
        self.keytol.setValue(o.key_tolerance)
        self.fps.setValue(o.resample_fps)
        self.unity.setChecked(o.unity_helper)
        self.godot.setChecked(o.godot_helper)
        self._fill_pieces()
        self._refresh()

    def _fill_pieces(self) -> None:
        scene = self.result.scene
        nodes = [scene.nodes[i] for i in scene.mesh_nodes() if scene.nodes[i].skin is None]
        self.table.setRowCount(len(nodes))
        for r, n in enumerate(nodes):
            self.table.setItem(r, 0, QTableWidgetItem(n.name))
            c = _combo([("", "(default)")] + PIVOTS[:3])
            _set(c, self.opts.piece_pivots.get(n.name, "") if isinstance(self.opts.piece_pivots.get(n.name), str) else "")
            self.table.setCellWidget(r, 1, c)

    def options(self) -> ExportOptions:
        o = copy.deepcopy(self.opts)
        o.format, o.up_axis, o.texture, o.filtering = (self.fmt.currentData(), self.up.currentData(),
                                                       self.tex.currentData(), self.flt.currentData())
        o.scale, o.fbx_unit_cm = self.scale.value(), self.unit.value()
        o.weld, o.keep_separate, o.pivot = self.weld.isChecked(), self.sep.isChecked(), self.pivot.currentData()
        o.custom_pivot = [self.cx.value(), self.cy.value(), self.cz.value()]
        o.key_reduce, o.key_tolerance, o.resample_fps = self.keyred.isChecked(), self.keytol.value(), self.fps.value()
        o.unity_helper, o.godot_helper = self.unity.isChecked(), self.godot.isChecked()
        o.piece_pivots = {}
        for r in range(self.table.rowCount()):
            v = self.table.cellWidget(r, 1).currentData()
            if v:
                o.piece_pivots[self.table.item(r, 0).text()] = v
        return o

    def _refresh(self) -> None:
        fmt = self.fmt.currentData()
        sep = self.sep.isChecked()
        self.table.setEnabled(sep)
        for w in (self.cx, self.cy, self.cz):
            w.setEnabled(self.pivot.currentData() == "custom")
        self.keytol.setEnabled(self.keyred.isChecked())
        is_gltf = fmt in ("glb", "gltf")
        self.up.setEnabled(not is_gltf)
        self.scale.setEnabled(not is_gltf)
        self.unit.setEnabled(fmt == "fbx")
        scene = self.result.scene
        notes = []
        if is_gltf:
            notes.append("glTF is always Y-up, metres.")
        if fmt == "obj" and (scene.rigged or scene.clips):
            notes.append("OBJ is static only: the skeleton, skin weights and animation will not be exported.")
        if fmt == "obj" and sep:
            notes.append("OBJ has no per-object pivots: separate pieces are written in world space.")
        self.warn.setText(" ".join(notes))

    # ------------------------------------------------------------------ export
    def _export(self) -> None:
        o = self.options()
        ext = {"glb": ".glb", "gltf": ".gltf", "obj": ".obj", "fbx": ".fbx"}[o.format]
        start = Path(self.prefs.last_dir or Path(self.source_path).parent) / (Path(self.source_path).stem + "_crunch" + ext)
        path, _ = QFileDialog.getSaveFileName(self, "Export", str(start), f"{o.format.upper()} (*{ext})")
        if not path:
            return
        try:
            warnings = export(self.result.scene, path, o, palette=self.result.palette)
        except Exception as exc:  # any writer failure is shown, never crashes the app
            import logging
            logging.getLogger(__name__).exception("export failed")
            show_error(self, "Export failed", f"Could not write {Path(path).name}.", str(exc))
            return
        self.opts = o
        if warnings:
            show_error(self, "Exported with warnings", "\n".join(warnings))
        self.accept()


def _combo(items) -> QComboBox:
    c = QComboBox()
    for v, t in items:
        c.addItem(t, v)
    return c


def _set(c: QComboBox, value) -> None:
    i = c.findData(value)
    c.setCurrentIndex(max(i, 0))


def _spin(lo, hi, dec) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    return s
