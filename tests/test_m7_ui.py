"""UI tests. They need a Qt platform with OpenGL; they skip cleanly where there is none (headless CI)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QSurfaceFormat  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.pipeline import convert  # noqa: E402
from core.settings import Settings  # noqa: E402
from tests import meshes  # noqa: E402


@pytest.fixture(scope="module")
def app():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    QSurfaceFormat.setDefaultFormat(fmt)
    a = QApplication.instance() or QApplication([])
    yield a


def test_headless_screenshot_has_no_gl_errors(app, tmp_path):
    from ui.renderer import render_offscreen
    r = convert(meshes.car(), Settings(target_tris=150, tex_size=64))
    try:
        img, err = render_offscreen(r.scene, (r.texture.data * 255).astype(np.uint8), (320, 240),
                                    wireframe=True, show_atlas=True, dither=True)
    except RuntimeError as exc:
        pytest.skip(f"no OpenGL context: {exc}")
    assert err == 0
    img.save(str(tmp_path / "shot.png"))
    px = np.array([[img.pixelColor(x, y).red() for x in range(0, 320, 8)] for y in range(0, 240, 8)])
    assert px.max() > px.min()  # something other than background was drawn


def _settle(app, w) -> None:
    """Run queued/debounced conversions to completion and deliver their signals."""
    for _ in range(3):
        w.converter.wait()
        app.processEvents()
        w.converter.timer.stop()
        w.converter._start() if w.converter.pending or w.converter.timer.isActive() else None
        w.converter.wait()
        app.processEvents()


def test_window_convert_undo_redo(app, tmp_path):
    from core.io_gltf import write_gltf
    from ui.mainwindow import MainWindow
    from ui.prefs import Prefs
    write_gltf(meshes.torus(), tmp_path / "torus.glb")
    w = MainWindow(Prefs())

    def settle():
        _settle(app, w)

    assert w.open_file(str(tmp_path / "torus.glb"))
    settle()
    assert w.result is not None and w.result.stats["triangles"] == 1000
    w._setting_changed("target_tris", 400)
    w.converter._start()
    settle()
    assert w.result.stats["triangles"] == 400
    w.undo.undo()
    w.converter._start()
    settle()
    assert w.settings.target_tris == 1000 and w.result.stats["triangles"] == 1000
    w.undo.redo()
    w.converter._start()
    settle()
    assert w.settings.target_tris == 400
    w._piece_importance([w.scene.mesh_nodes()[0]], 2.0)
    assert w.settings.override(w.scene.mesh_nodes()[0]).importance == 2.0
    w.undo.undo()
    assert w.settings.override(w.scene.mesh_nodes()[0]).importance == 1.0
    w.close()


def test_bad_file_does_not_crash(app, tmp_path, monkeypatch):
    from ui import mainwindow
    from ui.mainwindow import MainWindow
    from ui.prefs import Prefs
    shown = []
    monkeypatch.setattr(mainwindow, "show_error", lambda *a, **k: shown.append(a))
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not a glb")
    w = MainWindow(Prefs())
    assert not w.open_file(str(bad))
    assert shown and w.scene is None
    w.close()


def test_palette_editor_edit_undo_redo(app):
    from ui.palette_editor import PaletteEditor
    ed = PaletteEditor(["#000000", "#ffffff", "#ff0000"], "Test")
    ed.select(2)
    ed.add()
    assert len(ed.colors) == 4
    ed._replace("#00ff00")
    assert ed.colors[ed.current] == "#00ff00"
    ed.stack.undo()
    ed.stack.undo()
    assert ed.colors == ["#000000", "#ffffff", "#ff0000"]
    ed.stack.redo()
    assert len(ed.colors) == 4
    assert ed.result_palette()[0] == "Test"


def test_dialogs_construct(app):
    from core.export import ExportOptions
    from ui.batch_dialog import BatchDialog
    from ui.export_dialog import ExportDialog
    from ui.prefs import Prefs
    from ui.prefs_dialog import PreferencesDialog
    r = convert(meshes.car(), Settings(target_tris=100, tex_size=32))
    d = ExportDialog(ExportOptions(keep_separate=True), r, "car.glb", Prefs())
    assert d.table.rowCount() == 5 and d.options().keep_separate
    BatchDialog(Settings(), ExportOptions(), Prefs())
    PreferencesDialog(Prefs())


def test_preserve_uvs_shortfall_warning(app, tmp_path):
    """Preserve original UVs can stall above the target: the UI says so next to the controls, without a dialog."""
    from core.io_gltf import write_gltf
    from ui.mainwindow import MainWindow
    from ui.prefs import Prefs
    write_gltf(meshes.uv_sphere(), tmp_path / "s.glb")
    w = MainWindow(Prefs())
    assert w.open_file(str(tmp_path / "s.glb"))
    _settle(app, w)
    w._setting_changed("uv_mode", "preserve")
    w._setting_changed("target_tris", 100)
    w.converter._start()
    _settle(app, w)
    s = w.result.stats
    assert s["uv_preserve_shortfall"] and s["triangles"] > 110
    label = w.properties.info["Geometry"]
    assert label.objectName() == "warn" and str(s["triangles"]) in label.text() and "100" in label.text()
    assert "Preserve original UVs" in w.status.text()
    assert QApplication.activeModalWidget() is None  # non-blocking
    w._setting_changed("uv_mode", "atlas")
    w.converter._start()
    _settle(app, w)
    assert not w.result.stats["uv_preserve_shortfall"] and w.properties.info["Geometry"].objectName() != "warn"
    w.close()
