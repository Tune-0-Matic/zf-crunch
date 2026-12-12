from pathlib import Path

import numpy as np
import pytest

from core.export import ExportOptions, export
from core.io_gltf import read_gltf, write_gltf
from core.loader import load_model
from core.pipeline import convert
from core.settings import Settings
from tests import meshes

ASSETS = Path(__file__).resolve().parent.parent / "test_assets"


@pytest.mark.parametrize("ext", ["glb", "gltf"])
@pytest.mark.parametrize("name", list(meshes.ALL))
def test_round_trip_keeps_counts(tmp_path, name, ext):
    s = meshes.ALL[name]()
    write_gltf(s, tmp_path / f"m.{ext}")
    r = read_gltf(tmp_path / f"m.{ext}")
    assert r.summary() == s.summary()
    assert len(r.mesh_nodes()) == len(s.mesh_nodes())


def test_round_trip_geometry_and_texture(tmp_path):
    s = meshes.cube()
    write_gltf(s, tmp_path / "c.glb")
    r = read_gltf(tmp_path / "c.glb")
    a, b = s.meshes[0], r.meshes[0]
    assert np.allclose(a.positions, b.positions) and np.allclose(a.uvs[0], b.uvs[0])
    ta, tb = s.materials[0].base_color_tex.data, r.materials[0].base_color_tex.data
    assert np.abs(ta - tb).max() <= 1 / 255 + 1e-6


def test_skin_and_animation_round_trip(tmp_path):
    s = meshes.skinned_cylinder()
    write_gltf(s, tmp_path / "s.glb")
    r = read_gltf(tmp_path / "s.glb")
    assert r.joint_count() == 3 and len(r.clips) == 1
    assert np.isclose(r.clips[0].duration, s.clips[0].duration)
    m = r.meshes[r.nodes[r.mesh_nodes()[0]].mesh]
    assert np.allclose(m.weights.sum(1), 1.0, atol=1e-5)
    assert np.allclose(r.skins[0].inverse_bind, s.skins[0].inverse_bind, atol=1e-6)
    for ca, cb in zip(s.clips[0].channels, r.clips[0].channels):
        assert ca.node == cb.node and ca.path == cb.path
        assert np.allclose(ca.values, cb.values, atol=1e-6)


def test_converted_skinned_export_round_trip(tmp_path):
    r = convert(meshes.skinned_cylinder(), Settings(target_mode="percent", keep_percent=50, tex_size=32))
    export(r.scene, tmp_path / "s.glb", ExportOptions(format="glb"), palette=r.palette)
    back = read_gltf(tmp_path / "s.glb")
    assert back.joint_count() == 3 and len(back.clips) == 1
    assert np.isclose(back.clips[0].duration, 1.0)
    m = back.meshes[back.nodes[back.mesh_nodes()[0]].mesh]
    assert np.allclose(m.weights.sum(1), 1.0, atol=1e-4)


def test_shared_mesh_instances_become_separate_pieces(tmp_path):
    s = meshes.car()
    # make all wheels share one mesh, as glTF exporters often do
    for n in s.nodes[2:]:
        n.mesh = 1
    s.meshes = s.meshes[:2]
    write_gltf(s, tmp_path / "car.glb")
    r = read_gltf(tmp_path / "car.glb")
    assert len(r.mesh_nodes()) == 5
    assert len({r.nodes[i].mesh for i in r.mesh_nodes()}) == 5


def test_missing_external_texture_is_reported(tmp_path):
    # nested so the sibling-folder texture search cannot find other tests' files
    d = tmp_path / "only" / "model"
    d.mkdir(parents=True)
    s = meshes.cube()
    write_gltf(s, d / "c.gltf")
    for png in d.glob("*.png"):
        png.unlink()
    r = read_gltf(d / "c.gltf")
    assert r.materials[0].base_color_tex.missing


def _real_glbs():
    return sorted(ASSETS.glob("*.glb")) if ASSETS.is_dir() else []


@pytest.mark.skipif(not _real_glbs(), reason="no real assets in test_assets/")
@pytest.mark.parametrize("path", _real_glbs(), ids=lambda p: p.name)
def test_real_asset_round_trip(tmp_path, path):
    s = load_model(path)
    write_gltf(s, tmp_path / "x.glb")
    r = read_gltf(tmp_path / "x.glb")
    a, b = s.summary(), r.summary()
    assert a == b
