import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.anim import posed_meshes
from core.export import ExportOptions, export, preset
from core.fbx_nodes import parse, write_binary
from core.io_fbx import read_fbx, write_fbx
from core.loader import load_model
from core.pipeline import convert
from core.settings import Settings
from tests import meshes

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "test_assets"
BLENDER = next(iter(sorted((Path.home() / "Documents/Apps/Blender").glob("*/blender.exe"))), None) \
    if (Path.home() / "Documents/Apps/Blender").is_dir() else None


def _posed(scene, t=None, skinned_only=False):
    clip = scene.clips[0] if (t is not None and scene.clips) else None
    return np.concatenate([p for p, _, mi in posed_meshes(scene, clip, t or 0.0)
                           if not skinned_only or scene.meshes[mi].joints is not None])


@pytest.mark.parametrize("name", ["cube", "car", "skinned", "fence", "torus"])
def test_round_trip_counts_and_pose(tmp_path, name):
    s = meshes.ALL[name]()
    write_fbx(s, tmp_path / "m.fbx")
    back = read_fbx(tmp_path / "m.fbx")
    assert back.summary() == s.summary()
    assert np.allclose(_posed(s), _posed(back), atol=1e-5)
    for t in ((0.25, 0.5, 0.9) if s.clips else ()):
        assert np.allclose(_posed(s, t), _posed(back, t), atol=1e-4)


def test_uvs_normals_materials_survive(tmp_path):
    s = meshes.car()
    write_fbx(s, tmp_path / "c.fbx")
    back = read_fbx(tmp_path / "c.fbx")
    for a, b in zip(s.meshes, back.meshes):
        assert len(a.indices) == len(b.indices)
        # compare per-corner attributes (vertex order may differ after the reader's weld)
        assert np.allclose(np.sort(a.uvs[0][a.indices].reshape(-1, 2), 0), np.sort(b.uvs[0][b.indices].reshape(-1, 2), 0), atol=1e-6)
        assert np.allclose(np.sort(a.normals[a.indices].reshape(-1, 3), 0), np.sort(b.normals[b.indices].reshape(-1, 3), 0), atol=1e-5)
        assert sorted(np.unique(a.face_materials)) == sorted(np.unique(b.face_materials))


@pytest.mark.parametrize("name", ["unity", "unreal", "blender_fbx"])
def test_engine_presets_read_back_identical(tmp_path, name):
    """Z-up / cm presets: reading the file back (reader converts to Y-up metres) reproduces the pose."""
    r = convert(meshes.skinned_cylinder(), Settings(target_tris=150, tex_size=32))
    export(r.scene, tmp_path / "limb.fbx", preset(name), palette=r.palette)
    back = read_fbx(tmp_path / "limb.fbx")
    assert back.summary() == r.scene.summary()
    for t in (0.0, 0.5, 0.9):
        assert np.allclose(_posed(r.scene, t), _posed(back, t), atol=1e-4)
    assert (tmp_path / "limb.png").is_file() and not back.materials[0].base_color_tex.missing


def test_keep_separate_car_pivots_fbx(tmp_path):
    r = convert(meshes.car(), Settings(target_tris=150, tex_size=32, reduce_mode="pieces"))
    export(r.scene, tmp_path / "car.fbx", ExportOptions(format="fbx", keep_separate=True, pivot="bounds_center"), palette=r.palette)
    back = read_fbx(tmp_path / "car.fbx")
    assert len(back.mesh_nodes()) == 5
    for i in back.mesh_nodes():
        n = back.nodes[i]
        if n.name.startswith("wheel"):
            pos = back.meshes[n.mesh].positions
            assert np.allclose((pos.min(0) + pos.max(0)) / 2, 0, atol=1e-5)  # vertices local to the pivot
            assert abs(n.translation[1] - 0.35) < 0.05  # wheel hub height of the test car


def test_node_tree_rewrite(tmp_path):
    """parse -> write_binary -> read keeps the scene (record offsets, sentinels, compressed arrays)."""
    s = meshes.skinned_cylinder()
    write_fbx(s, tmp_path / "a.fbx")
    (tmp_path / "b.fbx").write_bytes(write_binary(parse((tmp_path / "a.fbx").read_bytes())))
    assert read_fbx(tmp_path / "b.fbx").summary() == s.summary()


ASCII_FBX = """; FBX 7.4.0 project file
FBXHeaderExtension:  {
\tFBXVersion: 7400
}
GlobalSettings:  {
\tProperties70:  {
\t\tP: "UpAxis", "int", "Integer", "",2
\t\tP: "UpAxisSign", "int", "Integer", "",1
\t\tP: "FrontAxis", "int", "Integer", "",1
\t\tP: "FrontAxisSign", "int", "Integer", "",-1
\t\tP: "UnitScaleFactor", "double", "Number", "",100
\t}
}
Objects:  {
\tGeometry: 10, "Geometry::quad", "Mesh" {
\t\tVertices: *12 {
\t\t\ta: 0,0,0,1,0,0,1,1,0,0,1,0
\t\t}
\t\tPolygonVertexIndex: *4 {
\t\t\ta: 0,1,2,-4
\t\t}
\t}
\tModel: 20, "Model::quad", "Mesh" {
\t\tProperties70:  {
\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",0,0,5
\t\t}
\t}
}
Connections:  {
\tC: "OO",20,0
\tC: "OO",10,20
}
"""


def test_ascii_fbx_and_z_up(tmp_path):
    p = tmp_path / "quad.fbx"
    p.write_text(ASCII_FBX)
    s = read_fbx(p)
    assert s.triangle_count == 2
    pos = _posed(s)
    assert np.allclose(pos[:, 1].min(), 5)  # Z-up translation (0, 0, 5) becomes Y-up height 5
    assert np.isclose(np.ptp(pos[:, 2]), 1) and np.isclose(np.ptp(pos[:, 0]), 1)


def test_bad_and_old_files(tmp_path):
    bad = tmp_path / "bad.fbx"
    bad.write_bytes(b"not an fbx at all")
    with pytest.raises(ValueError):
        load_model(bad)
    old = tmp_path / "old.fbx"
    old.write_text(ASCII_FBX.replace("FBXVersion: 7400", "FBXVersion: 6100"))
    with pytest.raises(ValueError, match="too old"):
        load_model(old)


def test_cli_converts_to_fbx(tmp_path):
    src = tmp_path / "car.glb"
    from core.io_gltf import write_gltf
    write_gltf(meshes.car(), src)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "cli", str(src), "--out", str(out), "--format", "fbx", "--tris", "150",
                        "--tex", "32"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert read_fbx(out / "car.fbx").triangle_count <= 165


def _ufbx_counts(path: Path) -> str:
    """Third-party parse in a child process (ufbx 0.0.5's bindings can segfault, which must not kill pytest)."""
    code = ("import ufbx,sys; s=ufbx.load_file(sys.argv[1]); "
            "print(len(s.meshes), len(s.skin_clusters), len(s.anim_stacks), sum(m.num_triangles for m in s.meshes))")
    return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60).stdout.strip()


def test_ufbx_reads_our_files(tmp_path):
    pytest.importorskip("ufbx")
    write_fbx(meshes.skinned_cylinder(), tmp_path / "limb.fbx")
    assert _ufbx_counts(tmp_path / "limb.fbx") == "1 3 1 416"
    write_fbx(meshes.car(), tmp_path / "car.fbx")
    assert _ufbx_counts(tmp_path / "car.fbx") == "5 0 0 204"


@pytest.mark.slow
@pytest.mark.skipif(BLENDER is None, reason="Blender not installed")
def test_blender_imports_our_fbx_and_poses_match(tmp_path):
    s = meshes.skinned_cylinder()
    write_fbx(s, tmp_path / "limb.fbx")
    times = (0.0, 0.25, 0.5)
    out = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python",
                          str(ROOT / "tools/blender_fbx_check.py"), "--", str(tmp_path / "limb.fbx"), *map(str, times)],
                         capture_output=True, text=True, timeout=240).stdout
    assert "meshes=1 armatures=1 actions=1 tris=416" in out, out
    rows = [list(map(float, ln.split()[1:])) for ln in out.splitlines() if ln.startswith("BOUNDS")]
    for (t, *b), tt in zip(rows, times):
        p = _posed(s, tt)
        ours = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)  # Blender is Z-up
        assert np.allclose(b, [*ours.min(0), *ours.max(0)], atol=2e-3), (t, b)


def _asset(rel: str) -> Path:
    p = ASSETS / rel
    if not p.is_file():
        pytest.skip(f"{rel} not present")
    return p


def test_real_static_fbx_with_textures():
    cone = read_fbx(_asset("fbx_cone/caution_cone.fbx"))
    assert cone.triangle_count == 40 and not cone.materials[0].base_color_tex.missing
    bottle = read_fbx(_asset("horror/Exports/FBX/HB_Bottle_Apothecary.fbx"))
    assert bottle.triangle_count == 220
    tex = bottle.materials[0].base_color_tex
    assert not tex.missing and "Textures" in tex.path  # found two folders up, next to Exports/
    pos = _posed(bottle)
    assert 0.2 < np.ptp(pos[:, 1]) < 0.25  # a ~22 cm bottle in metres, standing on Y


def test_blender_written_rig_matches_gltf_source():
    from core.io_gltf import read_gltf
    s = read_fbx(_asset("fbx_rig/limb_blender.fbx"))
    ref = read_gltf(_asset("fbx_rig/limb_src.glb"))
    assert s.joint_count() == 3 and len(s.clips) == 1
    for t in (0.0, 0.3, 0.5):
        a, b = _posed(s, t, True), _posed(ref, t, True)
        assert np.allclose(a.min(0), b.min(0), atol=5e-3) and np.allclose(a.max(0), b.max(0), atol=5e-3)


def _mixamo() -> Path:
    files = sorted((ASSETS / "mixamo").glob("*.fbx")) if (ASSETS / "mixamo").is_dir() else []
    if not files:
        pytest.skip("drop a Mixamo 'With Skin' FBX into test_assets/mixamo/")
    return files[0]


def _blender_bounds(path: Path, times) -> np.ndarray:
    out = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python",
                          str(ROOT / "tools/blender_fbx_check.py"), "--", str(path), *map(str, times)],
                         capture_output=True, text=True, timeout=600).stdout
    rows = [list(map(float, ln.split()[2:])) for ln in out.splitlines() if ln.startswith("BOUNDS")]
    assert len(rows) == len(times), out[-2000:]
    return np.array(rows)


def _our_bounds(scene, times) -> np.ndarray:
    rows = []
    for t in times:
        p = _posed(scene, t, skinned_only=True)
        b = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)  # Blender Z-up
        rows.append([*b.min(0), *b.max(0)])
    return np.array(rows)


def test_mixamo_reads_and_round_trips(tmp_path):
    src = _mixamo()
    s = read_fbx(src)
    assert s.rigged and s.joint_count() > 10 and len(s.clips) >= 1
    times = np.linspace(0, s.clips[0].duration, 5)
    write_fbx(s, tmp_path / "rt.fbx")
    back = read_fbx(tmp_path / "rt.fbx")
    assert back.summary() == s.summary()
    for t in times:
        assert np.allclose(_posed(s, t, True), _posed(back, t, True), atol=1e-4)


@pytest.mark.slow
@pytest.mark.skipif(BLENDER is None, reason="Blender not installed")
def test_mixamo_animation_matches_blender(tmp_path):
    """Blender's FBX importer (FBX-SDK-style evaluation) vs our reader, on the original file and on our re-export."""
    src = _mixamo()
    s = read_fbx(src)
    times = [round(x, 4) for x in np.linspace(0, s.clips[0].duration * 0.9, 4)]
    height = np.ptp(_posed(s, 0.0, True)[:, 1])
    ours = _our_bounds(s, times)
    assert np.abs(_blender_bounds(src, times) - ours).max() < 0.01 * height
    write_fbx(s, tmp_path / "rt.fbx")
    assert np.abs(_blender_bounds(tmp_path / "rt.fbx", times) - ours).max() < 0.01 * height
