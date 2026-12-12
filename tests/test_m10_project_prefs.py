"""M10: .zfc projects, preferences, theme/UI scale, error handling."""
import json
import logging
import shutil
import sys

import pytest

from core.export import ExportOptions
from core.io_gltf import write_gltf
from core.project import Project
from core.settings import Settings
from tests import meshes


def _settings() -> Settings:
    st = Settings(target_tris=321, reduce_mode="pieces", uv_seed=7, tex_size=64, colors=8, rgb555=True,
                  dither_pattern="bayer4", palette=["#000000", "#ff6a00", "#ffffff"], palette_name="Mine",
                  deleted_pieces=[2])
    st.set_override(1, tris=40, importance=2.0)
    return st


def test_project_round_trip_and_relative_source(tmp_path):
    folder = tmp_path / "work"
    (folder / "models").mkdir(parents=True)
    write_gltf(meshes.car(), folder / "models" / "car.glb")
    ex = ExportOptions(format="fbx", keep_separate=True, piece_pivots={"wheel0": "bottom_center"}, resample_fps=12)
    Project(str(folder / "models" / "car.glb"), _settings(), ex).save(folder / "car.zfc")
    raw = json.loads((folder / "car.zfc").read_text("utf-8"))
    assert raw["source"].replace("\\", "/") == "models/car.glb"  # relative, so the folder can move
    moved = tmp_path / "moved"
    shutil.move(str(folder), str(moved))
    p = Project.load(moved / "car.zfc")
    assert p.source.replace("\\", "/").endswith("moved/models/car.glb")
    assert p.settings == _settings() and p.export == ex


def test_project_load_errors(tmp_path):
    bad = tmp_path / "bad.zfc"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="cannot read"):
        Project.load(bad)
    other = tmp_path / "other.zfc"
    other.write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError, match="not a ZF Crunch project"):
        Project.load(other)


def test_hand_edited_values_fall_back_to_defaults(tmp_path, caplog):
    """Wrong types in a project file are dropped with a log line instead of crashing the pipeline later."""
    p = tmp_path / "edited.zfc"
    p.write_text(json.dumps({"zfcrunch_project": 1, "source": "x.glb",
                             "settings": {"target_tris": "lots", "colors": 12, "keep_percent": 40, "rgb555": "yes",
                                          "piece_overrides": {"0": {"tris": "many", "importance": 3}}, "future": 1},
                             "export": {"scale": "big", "format": "obj", "custom_pivot": [1, 2, 3]}}))
    with caplog.at_level(logging.WARNING):
        proj = Project.load(p)
    st, ex = proj.settings, proj.export
    assert st.target_tris == Settings().target_tris and st.colors == 12 and st.keep_percent == 40.0
    assert st.rgb555 is False and st.override(0).tris is None and st.override(0).importance == 3.0
    assert ex.scale == 1.0 and ex.format == "obj" and ex.custom_pivot == [1, 2, 3]
    assert "target_tris" in caplog.text and "scale" in caplog.text


def test_prefs_round_trip_clamp_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    from ui.prefs import Prefs
    p = Prefs(ui_scale=1.5, pixel_font=False, default_preset="unity")
    for i in range(14):
        p.add_recent(f"m{i}.glb")
    p.add_recent("m3.glb")
    assert p.recent_files[0] == "m3.glb" and len(p.recent_files) == 10 and p.recent_files.count("m3.glb") == 1
    p.save()
    assert Prefs.load() == p
    (tmp_path / "preferences.json").write_text(json.dumps({"ui_scale": 9, "pixel_font": "no"}))
    q = Prefs.load()
    assert q.ui_scale == 2.0 and q.pixel_font is True  # clamped / bad type -> default
    (tmp_path / "preferences.json").write_text("garbage")
    assert Prefs.load() == Prefs()


# ----------------------------------------------------------------------------------------- UI side

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    QSurfaceFormat.setDefaultFormat(fmt)
    yield QApplication.instance() or QApplication([])


@pytest.mark.parametrize("scale,px", [(0.75, 9), (1.0, 12), (1.5, 18), (2.0, 24)])
def test_font_scales_and_pixel_toggle(app, scale, px):
    from PySide6.QtGui import QFont
    from ui.theme import ui_font
    f = ui_font(True, scale)
    assert f.pixelSize() == px and f.styleStrategy() & QFont.NoAntialias
    plain = ui_font(False, scale)
    assert plain.pixelSize() == px and not plain.styleStrategy() & QFont.NoAntialias


def test_stylesheet_uses_accent_and_scales(app):
    from ui.theme import ACCENT, stylesheet
    assert ACCENT == "#FF6A00" and ACCENT in stylesheet(1.0)
    assert "padding: 8px" in stylesheet(2.0) and "padding: 4px" in stylesheet(1.0)


def test_preferences_dialog_applies_live(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    from ui.prefs import Prefs
    from ui.prefs_dialog import PreferencesDialog
    prefs = Prefs()
    d = PreferencesDialog(prefs)
    d.scale.setValue(150)
    d.pixel.setChecked(False)
    d._apply()
    from PySide6.QtGui import QFont
    assert app.font().pixelSize() == 18 and not app.font().styleStrategy() & QFont.NoAntialias
    assert Prefs.load().ui_scale == 1.5 and Prefs.load().pixel_font is False
    d.scale.setValue(100)
    d.pixel.setChecked(True)
    d._apply()
    assert app.font().pixelSize() == 12


def _settle(app, w):
    for _ in range(3):
        w.converter.wait()
        app.processEvents()
        w.converter.timer.stop()
        w.converter._start() if w.converter.pending or w.converter.timer.isActive() else None
        w.converter.wait()
        app.processEvents()


def test_window_save_and_reopen_project(app, tmp_path):
    from ui.mainwindow import MainWindow
    from ui.prefs import Prefs
    write_gltf(meshes.torus(), tmp_path / "torus.glb")
    w = MainWindow(Prefs())
    assert w.open_file(str(tmp_path / "torus.glb"))
    _settle(app, w)
    w._setting_changed("target_tris", 300)
    w.export_opts = ExportOptions(format="obj", scale=2.0)
    w.project_path = str(tmp_path / "t.zfc")
    w.save_project()
    w.close()
    w2 = MainWindow(Prefs())
    w2.open_project(str(tmp_path / "t.zfc"))
    _settle(app, w2)
    assert w2.settings.target_tris == 300 and w2.export_opts.format == "obj" and w2.export_opts.scale == 2.0
    assert w2.result.stats["triangles"] == 300 and w2.project_path == str(tmp_path / "t.zfc")
    w2.close()


def test_window_project_with_moved_model_asks_to_locate(app, tmp_path, monkeypatch):
    import ui.mainwindow as mw
    from ui.prefs import Prefs
    write_gltf(meshes.cube(), tmp_path / "cube.glb")
    Project(str(tmp_path / "gone.glb"), Settings(target_tris=12)).save(tmp_path / "p.zfc")
    asked = []
    monkeypatch.setattr(mw.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or mw.QMessageBox.Yes)
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", lambda *a, **k: (str(tmp_path / "cube.glb"), ""))
    w = mw.MainWindow(Prefs())
    w.open_project(str(tmp_path / "p.zfc"))
    assert asked and "gone.glb" in asked[0]
    assert w.source_path == str(tmp_path / "cube.glb") and w.project_path == str(tmp_path / "p.zfc")
    w.close()


def test_window_bad_project_shows_error_and_survives(app, tmp_path, monkeypatch):
    import ui.mainwindow as mw
    from ui.prefs import Prefs
    shown = []
    monkeypatch.setattr(mw, "show_error", lambda parent, title, msg, detail="": shown.append((title, msg)))
    (tmp_path / "broken.zfc").write_text("{")
    w = mw.MainWindow(Prefs())
    w.open_project(str(tmp_path / "broken.zfc"))
    assert shown and shown[0][0] == "Cannot open project" and w.scene is None
    w.close()


def test_excepthook_logs_and_shows_dialog(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    import ui.dialogs
    from ui.app import install_excepthook, setup_logging
    shown = []
    monkeypatch.setattr(ui.dialogs, "show_error", lambda parent, title, msg, detail="": shown.append((title, msg, detail)))
    old_hook, root = sys.excepthook, logging.getLogger()
    handlers = list(root.handlers)
    try:
        log_path = setup_logging()
        install_excepthook(log_path)
        try:
            raise RuntimeError("boom in a slot")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())
        for h in root.handlers:
            h.flush()
    finally:
        sys.excepthook = old_hook
        for h in root.handlers[:]:
            if h not in handlers:
                root.removeHandler(h)
                h.close()
    assert shown and "boom in a slot" in shown[0][1] and "still running" in shown[0][1]
    assert "Traceback" in shown[0][2]
    assert "boom in a slot" in (tmp_path / "zfcrunch.log").read_text("utf-8")


def test_texture_import_dialog_assigns_files(app, tmp_path):
    from core.scene import Texture
    from ui.dialogs import TextureImportDialog
    s = meshes.cube()
    s.materials[0].base_color_tex = Texture(path=str(tmp_path / "missing.png"))
    from PIL import Image
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(tmp_path / "found.png")
    d = TextureImportDialog(s, [(0, "base_color_tex")], str(tmp_path))
    d.choices[0] = str(tmp_path / "found.png")
    assert d.apply() == 1 and not s.materials[0].base_color_tex.missing


def test_cli_uses_project_and_flags_override(tmp_path):
    import subprocess
    from pathlib import Path
    from core.io_obj import read_obj
    root = Path(__file__).resolve().parents[1]
    write_gltf(meshes.torus(), tmp_path / "torus.glb")
    Project(str(tmp_path / "torus.glb"), Settings(target_tris=240, tex_size=32), ExportOptions(format="obj")).save(
        tmp_path / "t.zfc")
    run = lambda *extra: subprocess.run([sys.executable, "-m", "cli", "--project", str(tmp_path / "t.zfc"),  # noqa: E731
                                         "--out", str(tmp_path / "out"), *extra], cwd=root, capture_output=True, text=True)
    r = run()  # no inputs: the project's own model, its settings and its export format
    assert r.returncode == 0, r.stderr
    assert read_obj(tmp_path / "out" / "torus.obj").triangle_count == 240
    r = run("--tris", "120")
    assert r.returncode == 0 and read_obj(tmp_path / "out" / "torus.obj").triangle_count == 120
    (tmp_path / "bad.zfc").write_text("{")
    bad = subprocess.run([sys.executable, "-m", "cli", "--project", str(tmp_path / "bad.zfc")], cwd=root,
                         capture_output=True, text=True)
    assert bad.returncode == 2
