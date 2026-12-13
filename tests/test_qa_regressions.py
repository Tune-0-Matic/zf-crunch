"""Regression tests for the QA sweep (QA_SHEET.csv rows QA-01 .. QA-19)."""
import gzip
import json
import logging
import struct
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pytest

from cli.main import run as cli_run
from core import blend_file, colour, fbx_nodes
from core.batch import convert_many
from core.export import ExportOptions, load_user_presets, write_text_atomic
from core.io_gltf import read_gltf, write_gltf
from core.pipeline import convert
from core.project import Project
from core.settings import Settings
from tests import meshes

ROOT = Path(__file__).resolve().parents[1]
FAST = Settings(target_tris=60, tex_size=16, colors=4)
REPLICATED = {(c << 3) | (c >> 2) for c in range(32)}


# QA-01 / QA-02: batch output names ------------------------------------------------------------------

def test_batch_into_source_folder_never_overwrites_source(tmp_path):
    src = tmp_path / "src.glb"
    write_gltf(meshes.torus(), src)
    before = src.read_bytes()
    items = convert_many([src], FAST, ExportOptions(format="glb"), tmp_path)
    assert items[0].ok and items[0].output.name == "src_crunch.glb"
    assert src.read_bytes() == before


def test_batch_same_stem_inputs_get_distinct_outputs(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_gltf(meshes.car(), tmp_path / "a" / "chair.glb")
    write_gltf(meshes.torus(), tmp_path / "b" / "Chair.glb")
    items = convert_many([tmp_path / "a" / "chair.glb", tmp_path / "b" / "Chair.glb"], FAST,
                         ExportOptions(format="glb"), tmp_path / "out")
    names = [i.output.name for i in items]
    assert all(i.ok for i in items) and names == ["chair.glb", "Chair_2.glb"]
    assert len(list((tmp_path / "out").glob("*.glb"))) == 2
    assert all(read_gltf(tmp_path / "out" / n).triangle_count > 0 for n in names)


# QA-06 / QA-08 / QA-09: CLI validation and exit codes -----------------------------------------------

@pytest.fixture()
def model(tmp_path):
    write_gltf(meshes.cube(), tmp_path / "m.glb")
    return str(tmp_path / "m.glb")


@pytest.mark.parametrize("flag,value", [("--tris", "0"), ("--tris", "-5"), ("--keep-percent", "0"),
                                        ("--keep-percent", "150"), ("--pixel-size", "0"), ("--colors", "1"),
                                        ("--colors", "1000"), ("--occlusion", "5"), ("--resample-fps", "-1"),
                                        ("--tex", "3")])
def test_cli_rejects_out_of_range(model, tmp_path, capsys, flag, value):
    assert cli_run([model, "--out", str(tmp_path / "o"), flag, value]) == 2
    assert flag in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_unmatched_glob_fails_run(model, tmp_path):
    assert cli_run([model, str(tmp_path / "nothing*.fbx"), "--out", str(tmp_path / "o"), "--tex", "16"]) == 1
    assert (tmp_path / "o" / "m.glb").is_file()  # the real input was still converted


def test_cli_light_message(model, tmp_path, capsys):
    assert cli_run([model, "--out", str(tmp_path / "o"), "--light", "1,2"]) == 2
    assert "--light needs three numbers" in capsys.readouterr().err


# QA-07: atomic writes --------------------------------------------------------------------------------

def test_failed_save_keeps_old_file_and_no_temp(tmp_path, monkeypatch):
    p = tmp_path / "p.zfc"
    Project("x.glb", Settings(target_tris=111)).save(p)
    good = p.read_text("utf-8")
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        Project("x.glb", Settings(target_tris=222)).save(p)
    assert p.read_text("utf-8") == good and Project.load(p).settings.target_tris == 111
    assert [f.name for f in tmp_path.iterdir()] == ["p.zfc"]


def test_write_text_atomic_replaces(tmp_path):
    p = tmp_path / "f.json"
    write_text_atomic(p, "one")
    write_text_atomic(p, "two")
    assert p.read_text("utf-8") == "two" and len(list(tmp_path.iterdir())) == 1


# QA-10: unusable config folder -----------------------------------------------------------------------

def test_unusable_config_dir_does_not_stop_startup(tmp_path, monkeypatch):
    (tmp_path / "afile").write_text("x")
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path / "afile" / "sub"))
    from ui.app import setup_logging
    from ui.prefs import Prefs
    assert Prefs.load() == Prefs()
    assert load_user_presets() == {}
    root = logging.getLogger()
    handlers = list(root.handlers)
    try:
        assert setup_logging().startswith("the console")
    finally:
        for h in root.handlers[:]:
            if h not in handlers:
                root.removeHandler(h)


def test_presets_file_not_an_object(tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    (tmp_path / "export_presets.json").write_text("[1, 2]")
    assert load_user_presets() == {}


# QA-11: decompression limits -------------------------------------------------------------------------

def test_blend_decompression_is_capped(monkeypatch):
    import zstandard
    monkeypatch.setattr(blend_file, "MAX_DECOMPRESSED", 1 << 20)
    payload = b"\0" * (3 << 20)
    for packed in (zstandard.ZstdCompressor().compress(payload), gzip.compress(payload)):
        with pytest.raises(ValueError, match="refusing"):
            blend_file.decompress(packed)
    small = b"BLENDER" * 10
    assert blend_file.decompress(gzip.compress(small)) == small


def test_fbx_array_inflates_only_declared_size(monkeypatch):
    def prop(count, raw):
        comp = zlib.compress(raw)
        return b"i" + struct.pack("<III", count, 1, len(comp)) + comp
    arr, _ = fbx_nodes._read_prop(prop(3, np.arange(3, dtype="<i4").tobytes()), 0)
    assert arr.tolist() == [0, 1, 2]
    arr, _ = fbx_nodes._read_prop(prop(2, b"\0" * (8 << 20)), 0)  # 8 MB bomb, 2 declared ints
    assert arr.tolist() == [0, 0]
    monkeypatch.setattr(fbx_nodes, "MAX_ARRAY_BYTES", 1024)
    with pytest.raises(ValueError, match="limit"):
        fbx_nodes._read_prop(prop(1000, b"\0" * 4000), 0)


# QA-13 / QA-15 / QA-16 / QA-17: config and packaging -------------------------------------------------

def test_old_prefs_with_removed_field_still_load(tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    (tmp_path / "preferences.json").write_text(json.dumps({"ui_scale": 1.25, "preview_res": "640x480"}))
    from ui.prefs import Prefs
    assert Prefs.load().ui_scale == 1.25 and not hasattr(Prefs(), "preview_res")


def test_runtime_requirements_match_pyproject():
    def names(lines):
        return {ln.split("#")[0].split(">=")[0].strip().lower() for ln in lines if ln.split("#")[0].strip()}
    req = names((ROOT / "requirements.txt").read_text().splitlines())
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert names(proj["dependencies"]) == req and "ufbx" not in req
    assert proj["requires-python"] == ">=3.12"


def test_blender_env_override(tmp_path, monkeypatch):
    from tests.apps import find_blender
    exe = tmp_path / "blender.exe"
    exe.write_text("")
    monkeypatch.setenv("ZFCRUNCH_BLENDER", str(exe))
    assert find_blender() == exe


# QA-19: RGB555 expansion -----------------------------------------------------------------------------

def test_rgb555_bit_replication():
    v = np.rint(colour.snap_rgb555(np.linspace(0, 1, 1001)[:, None].repeat(3, 1)) * 255).astype(int)
    assert v.max() == 255 and v.min() == 0 and set(v.ravel()) <= REPLICATED
    assert len(set(v.ravel())) == 32
    raw = np.rint(colour.snap_rgb555(np.array([[1.0, 0.0, 0.5]]), raw=True) * 255).astype(int)
    assert raw.tolist() == [[248, 0, 128]]


def test_rgb555_pipeline_output_values():
    for palette in (None, ["#ffffff", "#000000", "#808080"]):
        r = convert(meshes.uv_sphere(), Settings(tex_size=32, colors=32, rgb555=True, palette=palette))
        v = np.rint(r.texture.data[..., :3] * 255).astype(int)
        assert set(v.ravel()) <= REPLICATED
    r = convert(meshes.uv_sphere(), Settings(tex_size=32, colors=3, rgb555=True, palette=["#ffffff", "#000000"]))
    assert {0, 255} <= set(np.rint(r.palette * 255).astype(int).ravel())


# QA-04 / QA-05 / QA-12: UI ---------------------------------------------------------------------------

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


def test_export_blocked_while_conversion_pending(app, tmp_path, monkeypatch):
    import ui.mainwindow as mw
    from ui.prefs import Prefs
    shown = []
    monkeypatch.setattr(mw, "show_error", lambda parent, title, msg, detail="": shown.append(title))
    write_gltf(meshes.torus(), tmp_path / "t.glb")
    w = mw.MainWindow(Prefs())
    assert w.open_file(str(tmp_path / "t.glb"))
    w.converter.wait()
    app.processEvents()
    w.converter.timer.stop()
    w.converter.wait()
    app.processEvents()
    assert w.result is not None
    w._setting_changed("target_tris", 200)  # starts the debounce timer
    w.export_dialog()
    assert shown == ["Conversion in progress"]
    w.converter.timer.stop()
    w.converter.wait()
    w.close()


def test_batch_close_cancels_without_blocking(app):
    from ui.batch_dialog import BatchDialog
    from ui.prefs import Prefs
    d = BatchDialog(Settings(), ExportOptions(), Prefs())
    d.show()
    d.running = True  # as if a job were mid-file
    d.reject()  # Esc / window X / Close
    assert d.isVisible() and d.cancel_requested and not d.run_btn.isEnabled()
    d._done()  # the job finishes its current file
    assert not d.isVisible()
    d2 = BatchDialog(Settings(), ExportOptions(), Prefs())
    d2.show()
    d2.reject()  # idle: closes at once
    assert not d2.isVisible()
