import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from core import export as ex
from core.anim import posed_meshes
from core.export import ExportOptions, convert_axes, export, reduce_keys, resample
from core.io_gltf import read_gltf
from core.io_obj import read_obj
from core.pipeline import convert
from core.scene import Channel
from core.settings import Settings
from tests import meshes


def test_z_up_conversion_keeps_pose_consistent():
    """Every posed vertex of the converted scene equals the original posed vertex rotated to Z-up and scaled."""
    s = meshes.skinned_cylinder()
    z = convert_axes(s, "z", 100.0)
    R = ex.Y_TO_Z_UP * 100.0
    for t in (0.0, 0.5, 0.8):
        a = posed_meshes(s, s.clips[0], t)[0][0]
        b = posed_meshes(z, z.clips[0], t)[0][0]
        assert np.allclose(a @ R.T, b, atol=1e-3)


def test_z_up_static_car_points_up():
    s = meshes.car()
    z = convert_axes(s, "z", 1.0)
    w = z.world_matrices()
    top = max((z.meshes[z.nodes[i].mesh].positions @ w[i][:3, :3].T + w[i][:3, 3])[:, 2].max() for i in z.mesh_nodes())
    assert np.isclose(top, 0.8, atol=1e-4)  # body top was y = 0.8


def test_user_presets_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("ZFCRUNCH_CONFIG_DIR", str(tmp_path))
    o = ExportOptions(format="obj", scale=2.5, keep_separate=True, pivot="bottom_center")
    ex.save_user_preset("My Props", o)
    # a "restart": nothing cached in memory, read back from disk
    loaded = ex.preset("My Props")
    assert loaded == o
    ex.delete_user_preset("My Props")
    assert "My Props" not in ex.load_user_presets()
    with pytest.raises(ValueError):
        ex.preset("nope")


def test_builtin_presets():
    assert ex.preset("unreal").up_axis == "z" and ex.preset("unreal").scale == 100.0
    assert ex.preset("godot").format == "glb" and ex.preset("unity").format == "fbx"


def test_key_reduction_drops_linear_keys():
    t = np.linspace(0, 1, 31)
    v = np.stack([t * 2, np.zeros_like(t), np.zeros_like(t)], 1)
    r = reduce_keys(Channel(0, "translation", t, v), 1e-4)
    assert len(r.times) == 2
    curve = np.stack([np.sin(t * 3), t, t], 1)
    r2 = reduce_keys(Channel(0, "translation", t, curve), 1e-3)
    assert 2 < len(r2.times) < 31
    # every original key is reproduced within tolerance
    idx = np.clip(np.searchsorted(r2.times, t, side="right") - 1, 0, len(r2.times) - 2)
    f = (t - r2.times[idx]) / (r2.times[idx + 1] - r2.times[idx])
    approx = r2.values[idx] + (r2.values[idx + 1] - r2.values[idx]) * f[:, None]
    assert np.abs(approx - curve).max() <= 1e-3 + 1e-9


def test_resample_gives_stepped_keys():
    s = meshes.skinned_cylinder()
    c = resample(s.clips[0].channels[0], 12)
    assert c.interpolation == "STEP"
    assert np.allclose(np.diff(c.times)[:-1], 1 / 12)
    assert np.isclose(c.times[-1], 1.0)


def test_bottom_center_pivot(tmp_path):
    r = convert(meshes.car(), Settings(target_tris=150, tex_size=32, reduce_mode="pieces"))
    export(r.scene, tmp_path / "c.glb", ExportOptions(keep_separate=True, pivot="bottom_center"), palette=r.palette)
    back = read_gltf(tmp_path / "c.glb")
    for n in back.nodes:
        assert np.isclose(back.meshes[n.mesh].positions[:, 1].min(), 0, atol=1e-5)


def test_merged_export_is_one_node(tmp_path):
    r = convert(meshes.car(), Settings(target_tris=150, tex_size=32))
    export(r.scene, tmp_path / "c.glb", ExportOptions(keep_separate=False), palette=r.palette)
    back = read_gltf(tmp_path / "c.glb")
    assert len(back.mesh_nodes()) == 1


def test_obj_export_warnings_and_scale(tmp_path):
    r = convert(meshes.skinned_cylinder(), Settings(target_tris=150, tex_size=32))
    w = export(r.scene, tmp_path / "s.obj", ExportOptions(format="obj", scale=100.0, up_axis="z"), palette=r.palette)
    assert any("static" in x for x in w)
    back = read_obj(tmp_path / "s.obj")
    assert np.isclose(back.meshes[0].positions[:, 2].max(), 300, atol=1)  # 3 m tall, Z-up, cm


def test_helpers_written(tmp_path):
    r = convert(meshes.cube(), Settings(tex_size=16))
    export(r.scene, tmp_path / "c.glb", ExportOptions(unity_helper=True, godot_helper=True), palette=r.palette)
    assert (tmp_path / "ZFCrunchImporter.cs").is_file() and (tmp_path / ".zfcrunch").is_file()
    assert "EditorScenePostImport" in (tmp_path / "zf_crunch_import.gd").read_text()


def _godot() -> str | None:
    cand = [os.environ.get("ZFCRUNCH_GODOT", ""), shutil.which("godot") or "",
            str(Path.home() / "Documents/Apps/Godot/Godot_v4.7.2-stable_win64_console.exe")]
    return next((c for c in cand if c and Path(c).is_file()), None)


GODOT_CHECK = """extends SceneTree
func _initialize():
	for f in ["car.glb", "limb.glb", "car.fbx", "limb.fbx"]:
		var scene = load("res://" + f)
		if scene == null:
			print("FAIL load " + f)
			continue
		var inst = scene.instantiate()
		var meshes = inst.find_children("*", "MeshInstance3D", true, false)
		var skels = inst.find_children("*", "Skeleton3D", true, false)
		var players = inst.find_children("*", "AnimationPlayer", true, false)
		var anims = 0
		for p in players:
			anims += p.get_animation_list().size()
		var filt = -1
		var mat = meshes[0].mesh.surface_get_material(0)
		if mat is BaseMaterial3D:
			filt = mat.texture_filter
		print("OK %s meshes=%d skeletons=%d anims=%d filter=%d" % [f, meshes.size(), skels.size(), anims, filt])
		inst.free()
	quit()
"""


@pytest.mark.slow
@pytest.mark.skipif(_godot() is None, reason="Godot 4 not installed")
def test_godot_imports_exports(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "project.godot").write_text('config_version=5\n[application]\nconfig/name="zfcheck"\n')
    car = convert(meshes.car(), Settings(target_tris=150, tex_size=32, reduce_mode="pieces"))
    export(car.scene, proj / "car.glb", ExportOptions(keep_separate=True, pivot="bounds_center"), palette=car.palette)
    limb = convert(meshes.skinned_cylinder(), Settings(target_tris=150, tex_size=32))
    export(limb.scene, proj / "limb.glb", ExportOptions(), palette=limb.palette)
    export(car.scene, proj / "car.fbx", ExportOptions(format="fbx", keep_separate=True, pivot="bounds_center"),
           palette=car.palette)
    export(limb.scene, proj / "limb.fbx", ex.preset("unity"), palette=limb.palette)
    (proj / "check.gd").write_text(GODOT_CHECK)
    g = _godot()
    subprocess.run([g, "--headless", "--path", str(proj), "--import"], capture_output=True, timeout=180)
    out = subprocess.run([g, "--headless", "--path", str(proj), "-s", "res://check.gd"],
                         capture_output=True, text=True, timeout=180).stdout
    print(out)
    assert "OK car.glb meshes=5" in out
    assert "OK limb.glb meshes=1 skeletons=1 anims=1" in out
    assert "OK car.fbx meshes=5" in out  # Godot's own FBX importer reads the binary FBX writer's output
    assert "OK limb.fbx meshes=1 skeletons=1 anims=1" in out
    assert "filter=0" in out  # BaseMaterial3D.TEXTURE_FILTER_NEAREST from the glTF sampler
