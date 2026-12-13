"""Side panels: properties tabs, pieces list, texture view and the animation bar."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QIntValidator, QPainter, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QMenu, QScrollArea, QSizePolicy, QSlider,
                               QSpinBox, QTabWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from core import dither
from core.palettes import BUILTIN
from .viewport import RESOLUTIONS

TEX_PRESETS = ["16", "32", "64", "128", "256", "512", "1024", "2048"]

# (kind, attr, label, extra...) per tab; kinds: int, float, slider, check, combo, texsize
GEOMETRY = [
    ("combo", "target_mode", "Target by", [("triangles", "Triangle count"), ("percent", "Percentage")]),
    ("int", "target_tris", "Triangles", 4, 500000, 50),
    ("float", "keep_percent", "Keep %", 0.1, 100.0, 1.0),
    ("combo", "reduce_mode", "Reduce", [("whole", "Whole model"), ("pieces", "Pieces")]),
    ("check", "remove_hidden", "Remove hidden faces"),
]
UV = [
    ("combo", "uv_mode", "UVs", [("atlas", "New atlas"), ("preserve", "Preserve original UVs")]),
    ("int", "uv_seed", "UV seed", 0, 99999, 1),
    ("texsize", "tex_size", "Texture size"),
    ("check", "pixel_size_mode", "Pixel Size mode"),
    ("float", "texels_per_unit", "Texels / unit", 1.0, 4096.0, 8.0),
    ("int", "padding", "Padding (px)", 0, 8, 1),
]
BAKE = [
    ("slider", "occlusion", "Occlusion", 0.0, 1.0),
    ("int", "ao_rays", "AO rays", 4, 128, 4),
    ("slider", "relief", "Relief", 0.0, 1.0),
    ("slider", "metal_darken", "Metal darken", 0.0, 1.0),
    ("slider", "emission", "Emission", 0.0, 2.0),
    ("check", "light_enabled", "Directional light"),
    ("float", "light_azimuth", "Light azimuth", -180.0, 180.0, 15.0),
    ("float", "light_elevation", "Light elevation", -90.0, 90.0, 5.0),
    ("slider", "light_strength", "Light strength", 0.0, 1.0),
    ("slider", "alpha_cutoff", "Alpha cutoff", 0.0, 1.0),
    ("combo", "supersample", "Supersample", [(0, "Auto"), (1, "1×"), (2, "2×"), (4, "4×")]),
]
COLOUR = [
    ("slider", "brightness", "Brightness", -1.0, 1.0),
    ("slider", "contrast", "Contrast", -1.0, 1.0),
    ("slider", "saturation", "Saturation", -1.0, 1.0),
    ("int", "colors", "Colours", 2, 256, 1),
    ("combo", "quantizer", "Quantiser", [("median_cut", "Median cut"), ("kmeans", "K-means")]),
    ("check", "rgb555", "Snap to RGB555 (PS1)"),
    ("check", "rgb555_raw", "Raw 5-bit (v<<3, white = 248)"),
    ("palette", "palette", "Palette"),
    ("combo", "dither_pattern", "Dither", [(p, dither.LABELS[p]) for p in dither.PATTERNS]),
    ("slider", "dither_strength", "Dither strength", 0.0, 1.0),
]


class PropertiesPanel(QWidget):
    changed = Signal(str, object)  # settings attribute, new value
    previewChanged = Signal(dict)
    paletteLoadRequested = Signal()
    paletteEditRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.widgets: dict[str, tuple[str, QWidget]] = {}
        self.tabs = QTabWidget()
        self.info = {}
        for name, spec in (("Geometry", GEOMETRY), ("UV", UV), ("Bake", BAKE), ("Colour", COLOUR)):
            self.tabs.addTab(self._tab(name, spec), name)
        self.tabs.addTab(self._preview_tab(), "Preview")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tabs)

    # --------------------------------------------------------------- building
    def _tab(self, name: str, spec: list) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        for row in spec:
            kind, attr, label = row[:3]
            widget = self._make(kind, attr, row[3:])
            if kind == "check":
                form.addRow("", widget)
            else:
                form.addRow(label, widget)
        info = QLabel("")
        info.setObjectName("dim")
        info.setWordWrap(True)
        form.addRow(info)
        self.info[name] = info
        return w

    def _make(self, kind: str, attr: str, extra: tuple) -> QWidget:
        emit = lambda v, a=attr: self.changed.emit(a, v)
        if kind == "int":
            w = QSpinBox()
            w.setRange(extra[0], extra[1])
            w.setSingleStep(extra[2])
            w.setKeyboardTracking(False)
            w.valueChanged.connect(emit)
        elif kind == "float":
            w = QDoubleSpinBox()
            w.setRange(extra[0], extra[1])
            w.setSingleStep(extra[2])
            w.setDecimals(2)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(emit)
        elif kind == "check":
            w = QCheckBox(dict((r[1], r[2]) for r in GEOMETRY + UV + BAKE + COLOUR)[attr])
            w.toggled.connect(emit)
        elif kind == "combo":
            w = QComboBox()
            for value, text in extra[0]:
                w.addItem(text, value)
            w.currentIndexChanged.connect(lambda i, a=attr, c=w: self.changed.emit(a, c.itemData(i)))
        elif kind == "slider":
            w = _FloatSlider(extra[0], extra[1])
            w.valueChanged.connect(emit)
        elif kind == "texsize":
            w = QComboBox()
            w.setEditable(True)
            w.addItems(TEX_PRESETS)
            w.lineEdit().setValidator(QIntValidator(4, 2048))
            w.lineEdit().editingFinished.connect(lambda c=w: self._tex_size(c))
            w.activated.connect(lambda _i, c=w: self._tex_size(c))
        elif kind == "palette":
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            combo = QComboBox()
            combo.addItem("Generated from model", None)
            for name in BUILTIN:
                combo.addItem(name, name)
            combo.activated.connect(lambda i, c=combo: self._palette_chosen(c))
            load = QToolButton(text="Load…")
            load.clicked.connect(self.paletteLoadRequested.emit)
            edit = QToolButton(text="Edit…")
            edit.clicked.connect(self.paletteEditRequested.emit)
            h.addWidget(combo, 1)
            h.addWidget(load)
            h.addWidget(edit)
            w.combo = combo
        else:
            raise ValueError(kind)
        self.widgets[attr] = (kind, w)
        return w

    def _tex_size(self, combo: QComboBox) -> None:
        try:
            v = int(combo.currentText())
        except ValueError:
            return
        self.changed.emit("tex_size", int(np.clip(v, 4, 2048)))

    def _palette_chosen(self, combo: QComboBox) -> None:
        name = combo.currentData()
        if name is None:
            self.changed.emit("palette", (None, ""))
        else:
            from core.palettes import to_hex, builtin
            self.changed.emit("palette", (to_hex(builtin(name)), name))

    def _preview_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        res = QComboBox()
        for k in RESOLUTIONS:
            res.addItem({"full": "Full resolution"}.get(k, k), k)
        res.currentIndexChanged.connect(lambda i: self.previewChanged.emit({"resolution": res.itemData(i)}))
        form.addRow("Resolution", res)
        self.preview_widgets = {"resolution": res}
        for key, text, default in (("snap", "Vertex snapping", True), ("affine", "Affine texture mapping", True),
                                   ("dither", "Screen dithering (15-bit)", False), ("wireframe", "Wireframe", False),
                                   ("xray", "X-ray", False), ("show_atlas", "Show atlas", False),
                                   ("turntable", "Turntable", False)):
            cb = QCheckBox(text)
            cb.setChecked(default)
            cb.toggled.connect(lambda v, k=key: self.previewChanged.emit({k: v}))
            form.addRow("", cb)
            self.preview_widgets[key] = cb
        flt = QComboBox()
        flt.addItem("Nearest", "nearest")
        flt.addItem("Linear", "linear")
        flt.currentIndexChanged.connect(lambda i: self.changed.emit("filtering", flt.itemData(i)))
        form.addRow("Filtering", flt)
        self.widgets["filtering"] = ("combo", flt)
        hint = QLabel("LMB orbit · MMB / Shift+LMB pan · wheel zoom\nCtrl+LMB or Q/E up/down · F frame · T turntable")
        hint.setObjectName("dim")
        form.addRow(hint)
        return w

    # --------------------------------------------------------------- state
    def load(self, st) -> None:
        """Show settings in the widgets without emitting changes."""
        for attr, (kind, w) in self.widgets.items():
            v = getattr(st, attr)
            target = w.combo if kind == "palette" else w
            target.blockSignals(True)
            if kind in ("int", "float", "slider"):
                w.setValue(v)
            elif kind == "check":
                w.setChecked(bool(v))
            elif kind == "combo":
                i = w.findData(v)
                w.setCurrentIndex(max(i, 0))
            elif kind == "texsize":
                w.setEditText(str(v))
            elif kind == "palette":
                if not v:
                    w.combo.setCurrentIndex(0)
                else:
                    i = w.combo.findData(st.palette_name)
                    if i < 0:
                        w.combo.addItem(st.palette_name or "Custom", st.palette_name or "Custom")
                        i = w.combo.count() - 1
                    w.combo.setCurrentIndex(i)
            target.blockSignals(False)
        self._enable(st)

    def _enable(self, st) -> None:
        on = {"target_tris": st.target_mode == "triangles", "keep_percent": st.target_mode == "percent",
              "texels_per_unit": st.pixel_size_mode, "tex_size": not st.pixel_size_mode,
              "light_azimuth": st.light_enabled, "light_elevation": st.light_enabled,
              "light_strength": st.light_enabled, "ao_rays": st.occlusion > 0,
              "dither_strength": st.dither_pattern != "none", "colors": not st.palette}
        for attr, enabled in on.items():
            self.widgets[attr][1].setEnabled(enabled)

    def set_info(self, tab: str, text: str, warn: bool = False) -> None:
        lab = self.info[tab]
        lab.setObjectName("warn" if warn else "dim")
        lab.setStyleSheet("")  # re-polish for the object name
        lab.setText(text)


class _FloatSlider(QWidget):
    valueChanged = Signal(float)

    def __init__(self, lo: float, hi: float):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.label = QLabel()
        self.label.setMinimumWidth(40)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.slider, 1)
        h.addWidget(self.label)
        self.slider.valueChanged.connect(self._changed)

    def _value(self) -> float:
        return round(self.lo + (self.hi - self.lo) * self.slider.value() / 100, 3)

    def _changed(self, _v) -> None:
        self.label.setText(f"{self._value():.2f}")
        self.valueChanged.emit(self._value())

    def setValue(self, v: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round((float(v) - self.lo) / (self.hi - self.lo) * 100))
        self.slider.blockSignals(False)
        self.label.setText(f"{float(v):.2f}")


class PiecesPanel(QWidget):
    """Pieces with triangle counts; right-click for per-piece actions."""
    targetRequested = Signal(list, object)  # node indices, tris or None
    importanceRequested = Signal(list, float)
    deleteRequested = Signal(list)
    mergeRequested = Signal(list)
    restoreRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Piece", "Source", "Output", "Notes"])
        self.tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.setRootIsDecorated(False)
        self.total = QLabel("")
        self.total.setObjectName("dim")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tree)
        lay.addWidget(self.total)

    def populate(self, scene, st, result=None) -> None:
        self.tree.clear()
        if scene is None:
            self.total.setText("")
            return
        out = {}
        if result is not None:
            for i in result.scene.mesh_nodes():
                out[i] = result.scene.meshes[result.scene.nodes[i].mesh].triangle_count
        deleted = {int(i) for i in st.deleted_pieces}
        merged_into = {int(i): int(g[0]) for g in st.merge_groups for i in g[1:]}
        for ni in scene.mesh_nodes():
            node = scene.nodes[ni]
            src = scene.meshes[node.mesh].triangle_count
            notes = []
            o = st.override(ni)
            if o.tris:
                notes.append(f"target {o.tris}")
            if o.importance != 1.0:
                notes.append(f"texels ×{o.importance:g}")
            if ni in merged_into:
                notes.append(f"merged into {scene.nodes[merged_into[ni]].name}")
            if ni in deleted:
                notes.append("deleted")
            item = QTreeWidgetItem([node.name, str(src), str(out.get(ni, "–")), ", ".join(notes)])
            item.setData(0, Qt.UserRole, ni)
            if ni in deleted or ni in merged_into:
                for c in range(4):
                    item.setForeground(c, QColor("#6a6a70"))
            self.tree.addTopLevelItem(item)
        for c in (1, 2):
            self.tree.resizeColumnToContents(c)
        if result is not None:
            self.total.setText(f"{len(scene.mesh_nodes())} pieces · {result.stats['source_triangles']} → "
                               f"{result.stats['triangles']} triangles")

    def selected(self) -> list[int]:
        return [it.data(0, Qt.UserRole) for it in self.tree.selectedItems()]

    def _menu(self, pos) -> None:
        nodes = self.selected()
        m = QMenu(self)
        if nodes:
            a = m.addAction("Set triangle target… (Pieces mode)")
            a.triggered.connect(lambda: self._ask_target(nodes))
            m.addAction("Clear triangle target").triggered.connect(lambda: self.targetRequested.emit(nodes, None))
            imp = m.addMenu("Texture importance")
            for v in (0.25, 0.5, 1.0, 2.0, 4.0):
                imp.addAction(f"{v:g}×").triggered.connect(lambda _c=False, v=v: self.importanceRequested.emit(nodes, v))
            m.addSeparator()
            merge = m.addAction("Merge selected")
            merge.setEnabled(len(nodes) > 1)
            merge.triggered.connect(lambda: self.mergeRequested.emit(nodes))
            m.addAction("Delete").triggered.connect(lambda: self.deleteRequested.emit(nodes))
            m.addSeparator()
        m.addAction("Restore deleted and merged pieces").triggered.connect(self.restoreRequested.emit)
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _ask_target(self, nodes: list[int]) -> None:
        v, ok = QInputDialog.getInt(self, "Triangle target", "Triangles for each selected piece:", 100, 4, 500000)
        if ok:
            self.targetRequested.emit(nodes, v)


class TextureView(QWidget):
    """The baked atlas at integer zoom with its palette swatches."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.zoom = 2
        self.image: QImage | None = None
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidget(self.label)
        scroll.setWidgetResizable(True)
        minus, plus = QToolButton(text="−"), QToolButton(text="+")
        minus.clicked.connect(lambda: self._set_zoom(self.zoom - 1))
        plus.clicked.connect(lambda: self._set_zoom(self.zoom + 1))
        self.zoom_label = QLabel()
        self.swatches = _Swatches()
        bar = QHBoxLayout()
        bar.addWidget(minus)
        bar.addWidget(self.zoom_label)
        bar.addWidget(plus)
        bar.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addWidget(scroll, 1)
        lay.addWidget(self.swatches)
        self._set_zoom(2)

    def set_texture(self, rgba: np.ndarray | None, palette: np.ndarray | None) -> None:
        if rgba is None:
            self.image = None
            self.label.clear()
        else:
            data = np.ascontiguousarray(np.clip(np.rint(rgba * 255), 0, 255).astype(np.uint8))
            h, w = data.shape[:2]
            self.image = QImage(data.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        self.swatches.set_palette(palette)
        self._set_zoom(self.zoom)

    def _set_zoom(self, z: int) -> None:
        self.zoom = int(np.clip(z, 1, 16))
        self.zoom_label.setText(f"{self.zoom}×")
        if self.image is not None:
            pm = QPixmap.fromImage(self.image.scaled(self.image.width() * self.zoom, self.image.height() * self.zoom,
                                                     Qt.IgnoreAspectRatio, Qt.FastTransformation))
            self.label.setPixmap(pm)


class _Swatches(QWidget):
    def __init__(self):
        super().__init__()
        self.colors: list = []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_palette(self, pal) -> None:
        self.colors = [] if pal is None else [QColor(*[int(round(c * 255)) for c in col]) for col in pal]
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        per_row = max(1, self.width() // 14)
        rows = max(1, -(-len(self.colors) // per_row))
        return QSize(200, rows * 14 + 4)

    def resizeEvent(self, e) -> None:
        self.updateGeometry()
        super().resizeEvent(e)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        per_row = max(1, self.width() // 14)
        for i, c in enumerate(self.colors):
            p.fillRect((i % per_row) * 14 + 2, (i // per_row) * 14 + 2, 12, 12, c)
        p.end()
        self.setFixedHeight(self.sizeHint().height())


class AnimationBar(QWidget):
    """Clip list, play/pause, timeline scrubbing and speed for rigged models."""
    poseChanged = Signal(object, float)  # clip or None, seconds

    def __init__(self, parent=None):
        super().__init__(parent)
        self.clips: list = []
        self.time = 0.0
        self.clip_box = QComboBox()
        self.play = QToolButton(text="▶")
        self.play.setCheckable(True)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.speed = QComboBox()
        for s in (0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{s:g}×", s)
        self.speed.setCurrentIndex(2)
        self.label = QLabel("0.00 s")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("Clip"), self.clip_box, self.play):
            lay.addWidget(w)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.label)
        lay.addWidget(self.speed)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.play.toggled.connect(self._toggle)
        self.slider.sliderMoved.connect(self._scrub)
        self.clip_box.currentIndexChanged.connect(lambda _i: self._seek(0.0))

    def set_clips(self, clips: list) -> None:
        self.timer.stop()
        self.play.setChecked(False)
        self.clips = clips
        self.clip_box.blockSignals(True)
        self.clip_box.clear()
        for c in clips:
            self.clip_box.addItem(f"{c.name} ({c.duration:.2f} s)")
        self.clip_box.blockSignals(False)
        self.setVisible(bool(clips))
        self._seek(0.0)

    def current(self):
        i = self.clip_box.currentIndex()
        return self.clips[i] if 0 <= i < len(self.clips) else None

    def _toggle(self, on: bool) -> None:
        self.play.setText("❚❚" if on else "▶")
        self.timer.start() if on else self.timer.stop()

    def _tick(self) -> None:
        clip = self.current()
        if clip is None or clip.duration <= 0:
            return
        self._seek((self.time + 0.033 * self.speed.currentData()) % clip.duration)

    def _scrub(self, v: int) -> None:
        clip = self.current()
        if clip is not None:
            self._seek(clip.duration * v / 1000)

    def _seek(self, t: float) -> None:
        clip = self.current()
        self.time = t
        if clip is not None and clip.duration > 0:
            self.slider.blockSignals(True)
            self.slider.setValue(int(1000 * t / clip.duration))
            self.slider.blockSignals(False)
        self.label.setText(f"{t:.2f} s")
        self.poseChanged.emit(clip, t)
