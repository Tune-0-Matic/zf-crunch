import gzip
import subprocess
from pathlib import Path

import numpy as np
import pytest

from core import mathutil
from core.export import ExportOptions, export
from core.io_blend import read_blend
from core.io_gltf import read_gltf
from core.loader import load_model
from core.pipeline import convert
from core.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "test_assets"
_BL_DIR = Path.home() / "Documents/Apps/Blender"
BLENDER = next(iter(sorted(_BL_DIR.glob("*/blender.exe"))), None) if _BL_DIR.is_dir() else None


def needs_blender(test):
    """Slow (excluded by default, run with `pytest -m slow`) and skipped without Blender."""
    return pytest.mark.slow(pytest.mark.skipif(BLENDER is None, reason="Blender not installed")(test))

Z_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # our Y-up back to Blender Z-up


def _blender(script: str, *args: str) -> str:
    return subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python", str(ROOT / "tools" / script),
                           "--", *args], capture_output=True, text=True, timeout=600).stdout


@pytest.fixture(scope="session")
def fixture_blend(tmp_path_factory) -> Path:
    if BLENDER is None:
        pytest.skip("Blender not installed")
    out = tmp_path_factory.mktemp("blend") / "fixture.blend"
    _blender("blender_blend_fixture.py", str(out))
    assert out.is_file()
    return out


def _compare_with_blender(path: Path) -> None:
    """Per object: triangle count, world bounds and mean UV must match what Blender evaluates."""
    ref = {}
    for line in _blender("blender_blend_check.py", str(path)).splitlines():
        if line.startswith("OBJ\t"):
            _, name, tris, bounds, uv = line.split("\t")
            ref[name] = (int(tris), np.array(bounds.split(), float), np.array(uv.split(), float))
    scene = read_blend(path)
    world = scene.world_matrices()
    assert sorted(scene.nodes[i].name for i in scene.mesh_nodes()) == sorted(ref)
    for i in scene.mesh_nodes():
        node = scene.nodes[i]
        mesh = scene.meshes[node.mesh]
        tris, bounds, uv = ref[node.name]
        assert len(mesh.indices) == tris, node.name
        p = mathutil.transform_points(world[i], mesh.positions).astype(np.float64) @ Z_TO_BLENDER.T
        ours = np.concatenate([p.min(0), p.max(0)])
        assert np.abs(ours - bounds).max() <= 1e-3 * max(1.0, np.abs(bounds).max()), node.name
        if mesh.uvs:
            local = mesh.positions.astype(np.float64) @ Z_TO_BLENDER.T
            rows = np.unique(np.round(np.concatenate([local, np.stack([mesh.uvs[0][:, 0], 1 - mesh.uvs[0][:, 1]], 1)], 1), 4), axis=0)
            assert np.abs(rows[:, 3:].mean(0) - uv).max() < 2e-3, node.name


@needs_blender
def test_fixture_matches_blender(fixture_blend):
    _compare_with_blender(fixture_blend)


@needs_blender
def test_fixture_contents(fixture_blend):
    s = read_blend(fixture_blend)
    names = {s.nodes[i].name for i in s.mesh_nodes()}
    assert names == {"Box", "Child", "Half", "TwoMat", "Ngon"}  # excluded / hidden collections and objects skipped
    mats = {m.name: m for m in s.materials}
    assert mats["Checker"].base_color_tex.data.shape == (4, 4, 4)  # packed image decoded
    assert mats["Checker"].normal_tex is not None and mats["Checker"].normal_scale == pytest.approx(0.5)
    assert mats["Fence"].alpha_mode == "MASK" and mats["Fence"].opacity_tex is None  # alpha from the colour map
    assert mats["Glow"].emissive[0] == pytest.approx(1.0) and mats["Glow"].emissive[1] > 0.5
    two = next(n for n in s.nodes if n.name == "TwoMat")
    used = {s.materials[k].name for k in np.unique(s.meshes[two.mesh].face_materials)}
    assert used == {"Red", "Glow"}  # slot 1 is object-linked and overrides the mesh's slot
    half = next(n for n in s.nodes if n.name == "Half")
    assert len(s.meshes[half.mesh].indices) == 4  # plane + mirrored copy


@needs_blender
def test_fixture_converts_and_exports(fixture_blend, tmp_path):
    r = convert(load_model(fixture_blend), Settings(target_tris=200, tex_size=32))
    export(r.scene, tmp_path / "f.glb", ExportOptions(keep_separate=True), palette=r.palette)
    assert read_gltf(tmp_path / "f.glb").summary()["triangles"] == r.scene.triangle_count


@needs_blender
def test_gzip_compressed_blend(fixture_blend, tmp_path):
    gz = tmp_path / "gz.blend"
    from core.blend_file import decompress
    gz.write_bytes(gzip.compress(decompress(fixture_blend.read_bytes())))  # 5.x saves zstd; re-pack as gzip
    assert read_blend(gz).summary() == read_blend(fixture_blend).summary()


def test_bad_and_old_blend(tmp_path):
    bad = tmp_path / "bad.blend"
    bad.write_bytes(b"not a blend file")
    with pytest.raises(ValueError):
        load_model(bad)
    old = tmp_path / "old.blend"
    old.write_bytes(b"BLENDER-v279" + b"\0" * 64)
    with pytest.raises(ValueError):
        load_model(old)


REAL = {  # file -> (Blender version, mesh objects, triangles)
    "blend/keypad_504/keypad_security_access.blend": (504, 2, 26),
    "blend/farm_501/Blender/HORROR_FARM_Free_Sample.blend": (501, 6, 6574),
    "blend/backrooms_402/Blender/PSXLevel94Pack.blend": (402, 28, 10438),  # after mirror-plane faces drop
    "conbini_psx.blend": (504, 196, 7052),
    "blend/gt_293/3000GT_1993_combined.blend": (293, 168, None),
}


def _asset(rel: str) -> Path:
    p = ASSETS / rel
    if not p.is_file():
        pytest.skip(f"{rel} not present")
    return p


@pytest.mark.parametrize("rel", list(REAL))
def test_real_blend_files(rel):
    from core.blend_file import BlendFile
    path = _asset(rel)
    version, objects, tris = REAL[rel]
    assert BlendFile(path.read_bytes()).version == version
    s = read_blend(path)
    assert len(s.mesh_nodes()) == objects
    if tris is not None:
        assert s.triangle_count == tris


@needs_blender
@pytest.mark.parametrize("rel", ["blend/farm_501/Blender/HORROR_FARM_Free_Sample.blend",
                                 "blend/backrooms_402/Blender/PSXLevel94Pack.blend"])
def test_real_blend_matches_blender(rel):
    """4.02 exercises CustomData meshes and mirror-object modifiers; 5.01 AttributeStorage + packed images."""
    _compare_with_blender(_asset(rel))


def test_packed_textures_in_real_file():
    s = read_blend(_asset("blend/farm_501/Blender/HORROR_FARM_Free_Sample.blend"))
    assert all(m.base_color_tex is not None and m.base_color_tex.data is not None for m in s.materials)
