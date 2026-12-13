"""Main window: wires the panels, viewport, converter and undo stack together."""
from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QDockWidget, QFileDialog, QLabel, QMainWindow, QMessageBox, QProgressBar, QVBoxLayout,
                               QWidget)

from core.export import ExportOptions, preset
from core.loader import EXTENSIONS, load_model
from core.palettes import load_palette, to_hex
from core.project import Project
from core.settings import Settings
from .dialogs import TextureImportDialog, show_error
from .panels import AnimationBar, PiecesPanel, PropertiesPanel, TextureView
from .prefs import Prefs
from .viewport import Viewport
from .worker import Converter

log = logging.getLogger(__name__)
MODEL_FILTER = "3D models (" + " ".join("*" + e for e in EXTENSIONS) + ")"


class SettingsCommand(QUndoCommand):
    """One undoable edit: settings before/after. Rapid edits of the same field merge into one step."""
    _ids: dict[str, int] = {}

    def __init__(self, win: "MainWindow", before: dict, after: dict, text: str, key: str | None = None):
        super().__init__(text)
        self.win, self.before, self.after, self.key = win, before, after, key
        self.stamp = time.monotonic()
        self.first = True

    def id(self) -> int:
        if self.key is None:
            return -1
        return SettingsCommand._ids.setdefault(self.key, len(SettingsCommand._ids) + 1)

    def mergeWith(self, other) -> bool:
        if other.key != self.key or other.stamp - self.stamp > 1.5:
            return False
        self.after, self.stamp = other.after, other.stamp
        return True

    def redo(self) -> None:
        if self.first:  # the change is already applied when pushed
            self.first = False
            return
        self.win.apply_settings(self.after)

    def undo(self) -> None:
        self.win.apply_settings(self.before)


class MainWindow(QMainWindow):
    def __init__(self, prefs: Prefs):
        super().__init__()
        self.prefs = prefs
        self.setWindowTitle("ZF Crunch")
        self.setAcceptDrops(True)
        self.resize(1400, 860)
        self.scene = None
        self.source_path = ""
        self.project_path = ""
        self.settings = Settings()
        self.export_opts = self._default_export()
        self.result = None
        self._first_result = False
        self.undo = QUndoStack(self)
        self.converter = Converter(self)
        self.converter.finished.connect(self._converted)
        self.converter.failed.connect(self._convert_failed)
        self.converter.progress.connect(self._progress)
        self._build()
        self.properties.load(self.settings)

    def _default_export(self) -> ExportOptions:
        try:
            return preset(self.prefs.default_preset)
        except ValueError:
            return ExportOptions()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.viewport = Viewport()
        self.anim_bar = AnimationBar()
        self.anim_bar.setVisible(False)
        self.anim_bar.poseChanged.connect(self.viewport.set_pose)
        self.drop_hint = QLabel("Drop a .glb, .gltf, .obj, .fbx or .blend file here — or use File › Open")
        self.drop_hint.setAlignment(Qt.AlignCenter)
        self.drop_hint.setObjectName("dim")
        centre = QWidget()
        lay = QVBoxLayout(centre)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.drop_hint)
        lay.addWidget(self.viewport, 1)
        lay.addWidget(self.anim_bar)
        self.setCentralWidget(centre)

        self.pieces = PiecesPanel()
        self.pieces.targetRequested.connect(self._piece_target)
        self.pieces.importanceRequested.connect(self._piece_importance)
        self.pieces.deleteRequested.connect(self._piece_delete)
        self.pieces.mergeRequested.connect(self._piece_merge)
        self.pieces.restoreRequested.connect(self._piece_restore)
        self.properties = PropertiesPanel()
        self.properties.changed.connect(self._setting_changed)
        self.properties.previewChanged.connect(lambda kw: self.viewport.set_options(**kw))
        self.properties.paletteLoadRequested.connect(self._load_palette)
        self.properties.paletteEditRequested.connect(self._edit_palette)
        self.texture_view = TextureView()
        docks = {}
        for title, widget, area in (("Pieces", self.pieces, Qt.LeftDockWidgetArea),
                                    ("Properties", self.properties, Qt.RightDockWidgetArea),
                                    ("Texture", self.texture_view, Qt.RightDockWidgetArea)):
            dock = QDockWidget(title, self)
            dock.setObjectName(title)
            dock.setWidget(widget)
            dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
            self.addDockWidget(area, dock)
            docks[title] = dock
        self.resizeDocks([docks["Properties"], docks["Texture"]], [430, 400], Qt.Vertical)
        self.resizeDocks([docks["Pieces"], docks["Properties"]], [300, 420], Qt.Horizontal)

        self.status = QLabel("Open a model to start.")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)
        self._menus()

    def _menus(self) -> None:
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self._action(fm, "&Open Model…", self.open_dialog, QKeySequence.Open)
        self.recent_menu = fm.addMenu("Open &Recent")
        self._refresh_recent()
        fm.addSeparator()
        self._action(fm, "Open &Project…", self.open_project_dialog, "Ctrl+Shift+O")
        self._action(fm, "&Save Project", self.save_project, QKeySequence.Save)
        self._action(fm, "Save Project &As…", self.save_project_as, "Ctrl+Shift+S")
        fm.addSeparator()
        self._action(fm, "&Export…", self.export_dialog, "Ctrl+E")
        self._action(fm, "&Batch Convert…", self.batch_dialog, "Ctrl+B")
        fm.addSeparator()
        self._action(fm, "&Quit", self.close, QKeySequence.Quit)
        em = mb.addMenu("&Edit")
        undo = self.undo.createUndoAction(self, "&Undo")
        undo.setShortcut(QKeySequence("Ctrl+Z"))
        redo = self.undo.createRedoAction(self, "&Redo")
        redo.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        em.addAction(undo)
        em.addAction(redo)
        em.addSeparator()
        self._action(em, "&Preferences…", self.preferences_dialog, QKeySequence.Preferences)
        vm = mb.addMenu("&View")
        self._action(vm, "&Frame Model", self.viewport.frame, "F")
        hm = mb.addMenu("&Help")
        self._action(hm, "&About ZF Crunch", self._about)

    def _action(self, menu, text, slot, shortcut=None) -> QAction:
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        for p in self.prefs.recent_files:
            self.recent_menu.addAction(p).triggered.connect(lambda _c=False, p=p: self.open_file(p))
        self.recent_menu.setEnabled(bool(self.prefs.recent_files))

    # ------------------------------------------------------------------ files
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        for url in e.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".zfc"):
                self.open_project(path)
            else:
                self.open_file(path)
            break

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open model", self.prefs.last_dir, MODEL_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str, settings: Settings | None = None) -> bool:
        """Load a model. Missing textures open the Texture Import dialog. Returns success."""
        try:
            self.status.setText(f"Loading {Path(path).name}…")
            scene = load_model(path)
        except ValueError as exc:
            show_error(self, "Cannot open model", str(exc))
            self.status.setText("Open a model to start.")
            return False
        missing = [(mi, slot) for mi, m in enumerate(scene.materials) for slot, t in m.textures().items() if t.missing]
        if missing:
            dlg = TextureImportDialog(scene, missing, str(Path(path).parent), self)
            if dlg.exec():
                dlg.apply()
        self.scene, self.source_path = scene, str(path)
        self.settings = settings or Settings()
        self.undo.clear()
        self.prefs.last_dir = str(Path(path).parent)
        self.prefs.add_recent(str(path))
        self.prefs.save()
        self._refresh_recent()
        self.setWindowTitle(f"ZF Crunch — {Path(path).name}")
        self.drop_hint.setVisible(False)
        self.properties.load(self.settings)
        self.anim_bar.set_clips(scene.clips)
        self.pieces.populate(scene, self.settings)
        self.result = None
        self._first_result = True
        self._update_rig_info()
        self.converter.request(self.scene, self.settings, immediate=True)
        return True

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", self.prefs.last_dir, "ZF Crunch project (*.zfc)")
        if path:
            self.open_project(path)

    def open_project(self, path: str) -> None:
        try:
            proj = Project.load(path)
        except ValueError as exc:
            show_error(self, "Cannot open project", str(exc))
            return
        source = proj.source
        if not Path(source).is_file():  # the model moved: let the user point at it instead of failing
            answer = QMessageBox.question(self, "Model not found", f"The project's model was not found:\n{source}\n\n"
                                          "Locate it?")
            if answer != QMessageBox.Yes:
                return
            source, _ = QFileDialog.getOpenFileName(self, "Locate model", str(Path(path).parent), MODEL_FILTER)
            if not source:
                return
        if self.open_file(source, proj.settings):
            self.export_opts = proj.export
            self.project_path = path

    def save_project(self) -> None:
        if not self.project_path:
            self.save_project_as()
            return
        try:
            Project(self.source_path, self.settings, self.export_opts).save(self.project_path)
            self.status.setText(f"Saved {Path(self.project_path).name}")
        except OSError as exc:
            show_error(self, "Cannot save project", str(exc))

    def save_project_as(self) -> None:
        if self.scene is None:
            return
        start = str(Path(self.source_path).with_suffix(".zfc"))
        path, _ = QFileDialog.getSaveFileName(self, "Save project", start, "ZF Crunch project (*.zfc)")
        if path:
            self.project_path = path
            self.save_project()

    def export_dialog(self) -> None:
        if self.result is None:
            show_error(self, "Nothing to export", "Open a model and wait for the conversion to finish.")
            return
        c = self.converter
        if c.running or c.pending or c.timer.isActive():  # the shown result is about to be replaced
            show_error(self, "Conversion in progress", "Wait for the current conversion to finish, then export.")
            return
        from .export_dialog import ExportDialog
        dlg = ExportDialog(self.export_opts, self.result, self.source_path, self.prefs, self)
        if dlg.exec():
            self.export_opts = dlg.options()

    def batch_dialog(self) -> None:
        from .batch_dialog import BatchDialog
        BatchDialog(self.settings, self.export_opts, self.prefs, self).exec()

    # ------------------------------------------------------------------ settings + undo
    def _push(self, before: dict, text: str, key: str | None = None) -> None:
        self.undo.push(SettingsCommand(self, before, self.settings.to_dict(), text, key))
        self._settings_applied()

    def _setting_changed(self, attr: str, value) -> None:
        before = self.settings.to_dict()
        if attr == "palette":
            self.settings.palette, self.settings.palette_name = value
        else:
            setattr(self.settings, attr, value)
        self._push(before, f"Change {attr.replace('_', ' ')}", key=attr)

    def apply_settings(self, d: dict) -> None:
        """Used by undo/redo: replace settings and refresh everything that shows them."""
        self.settings = Settings.from_dict(copy.deepcopy(d))
        self.properties.load(self.settings)
        self._settings_applied()

    def _settings_applied(self) -> None:
        self.properties._enable(self.settings)
        self.pieces.populate(self.scene, self.settings, self.result)
        self.viewport.alpha_cut = 0.5
        self.viewport.set_options(nearest=self.settings.filtering == "nearest")
        self._update_rig_info()
        if self.scene is not None:
            self.converter.request(self.scene, self.settings)

    def _piece_target(self, nodes: list, tris) -> None:
        before = self.settings.to_dict()
        for n in nodes:
            self.settings.set_override(n, tris=tris)
        if tris and self.settings.reduce_mode != "pieces":
            self.settings.reduce_mode = "pieces"
            self.properties.load(self.settings)
        self._push(before, "Set piece target")

    def _piece_importance(self, nodes: list, value: float) -> None:
        before = self.settings.to_dict()
        for n in nodes:
            self.settings.set_override(n, importance=value)
        self._push(before, "Set texture importance")

    def _piece_delete(self, nodes: list) -> None:
        before = self.settings.to_dict()
        live = [i for i in self.scene.mesh_nodes() if i not in self.settings.deleted_pieces]
        if len(set(live) - set(nodes)) == 0:
            show_error(self, "Cannot delete", "At least one piece must remain.")
            return
        self.settings.deleted_pieces = sorted(set(self.settings.deleted_pieces) | set(nodes))
        self._push(before, "Delete pieces")

    def _piece_merge(self, nodes: list) -> None:
        rigged = {self.scene.nodes[n].skin is not None for n in nodes}
        if len(rigged) > 1:
            show_error(self, "Cannot merge", "Rigged and static pieces cannot be merged.")
            return
        before = self.settings.to_dict()
        self.settings.merge_groups = self.settings.merge_groups + [sorted(nodes)]
        self._push(before, "Merge pieces")

    def _piece_restore(self) -> None:
        before = self.settings.to_dict()
        self.settings.deleted_pieces, self.settings.merge_groups = [], []
        self._push(before, "Restore pieces")

    def _load_palette(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load palette", self.prefs.last_dir,
                                              "Palettes (*.gpl *.pal *.act *.hex *.txt *.png *.bmp *.gif)")
        if not path:
            return
        try:
            name, cols = load_palette(path)
        except (ValueError, OSError) as exc:
            show_error(self, "Cannot read palette", str(exc))
            return
        self._setting_changed("palette", (to_hex(cols), name))
        self.properties.load(self.settings)

    def _edit_palette(self) -> None:
        from .palette_editor import PaletteEditor
        start = self.settings.palette or (to_hex(self.result.palette * 255) if self.result is not None else [])
        dlg = PaletteEditor(start, self.settings.palette_name or "Custom", self)
        if dlg.exec():
            name, hexes = dlg.result_palette()
            self._setting_changed("palette", (hexes, name))
            self.properties.load(self.settings)

    def preferences_dialog(self) -> None:
        from .prefs_dialog import PreferencesDialog
        PreferencesDialog(self.prefs, self).exec()

    # ------------------------------------------------------------------ conversion results
    def _progress(self, msg: str, frac: float) -> None:
        self.progress.setVisible(frac < 1.0)
        self.progress.setValue(int(frac * 100))
        self.progress.setFormat(msg)

    def _converted(self, result) -> None:
        self.result = result
        self.progress.setVisible(False)
        first = getattr(self, "_first_result", False)
        self._first_result = False
        self.viewport.set_result(result.scene, result.texture.data, reframe=first)
        self.anim_bar._seek(self.anim_bar.time)
        self.texture_view.set_texture(result.texture.data, result.palette)
        self.pieces.populate(self.scene, self.settings, result)
        s = result.stats
        self.status.setText(f"{s['source_triangles']} → {s['triangles']} triangles · {s['vertices']} vertices · "
                            f"{s['atlas_width']}×{s['atlas_height']} px · {s['colors']} colours · "
                            f"{s['times']['total']:.2f} s")
        self.properties.set_info("UV", f"Atlas {s['atlas_width']}×{s['atlas_height']}, "
                                       f"{s['atlas_utilization'] * 100:.0f}% used")
        self.properties.set_info("Colour", f"{s['colors']} colours in use")
        self._update_rig_info()
        if s.get("uv_preserve_shortfall"):  # non-blocking: shown next to the controls, conversion still applies
            self.properties.set_info("Geometry", f"Preserve original UVs reached {s['triangles']} of the "
                                                 f"{s['target_triangles']} triangle target. Turn it off "
                                                 "(UV tab) to reach the target.", warn=True)
        warn = [w for w in result.warnings]
        if warn:
            self.status.setText(self.status.text() + "  ·  ⚠ " + warn[0])

    def _convert_failed(self, msg: str) -> None:
        self.progress.setVisible(False)
        self.status.setText(f"Conversion failed: {msg}")

    def _update_rig_info(self) -> None:
        if self.scene is None or not self.scene.rigged:
            self.properties.set_info("Geometry", "")
            return
        from core.decimate import recommended_min_tris
        from core.pipeline import target_total
        verts = sum(self.scene.meshes[self.scene.nodes[i].mesh].positions.shape[0] for i in self.scene.mesh_nodes())
        rec = recommended_min_tris(self.scene.joint_count(), verts)
        target = target_total(self.scene.triangle_count, self.settings)
        text = f"Rigged: {self.scene.joint_count()} bones. Recommended minimum: {rec} triangles."
        if target < rec:
            self.properties.set_info("Geometry", text + "\nThe current target is below it: joints may not bend cleanly.",
                                     warn=True)
        else:
            self.properties.set_info("Geometry", text)

    def _about(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.about(self, "About ZF Crunch",
                          "ZF Crunch converts 3D models into low-poly, palettised, PS1-style game assets.\n"
                          "Works offline. No account needed.")

    def closeEvent(self, e) -> None:
        self.converter.wait()
        self.prefs.save()
        super().closeEvent(e)
