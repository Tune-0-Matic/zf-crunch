import numpy as np
import pytest

from core import mathutil
from core.io_obj import read_obj, write_obj
from core.textures import find_texture
from tests import meshes


@pytest.mark.parametrize("name", ["cube", "sphere", "torus", "car", "fence", "skinned"])
def test_procedural_meshes_are_valid(name):
    s = meshes.ALL[name]()
    for ni in s.mesh_nodes():
        m = s.meshes[s.nodes[ni].mesh]
        assert m.indices.max() < len(m.positions)
        # winding agrees with the authored normals (outward-facing)
        fn = mathutil.face_normals(m.positions, m.indices)
        vn = m.normals[m.indices].mean(1)
        assert (np.sum(fn * vn, 1) > 0).mean() > 0.95


def test_car_has_five_pieces():
    assert len(meshes.car().mesh_nodes()) == 5


def test_skinned_weights_sum_to_one():
    m = meshes.skinned_cylinder().meshes[0]
    assert np.allclose(m.weights.sum(1), 1.0)


@pytest.mark.parametrize("name", ["cube", "sphere", "car"])
def test_obj_round_trip(tmp_path, name):
    s = meshes.ALL[name]()
    write_obj(s, tmp_path / f"{name}.obj")
    r = read_obj(tmp_path / f"{name}.obj")
    a, b = s.summary(), r.summary()
    for k in ("triangles", "uv_sets", "materials"):
        assert a[k] == b[k], k
    assert len(r.mesh_nodes()) == len(s.mesh_nodes())
    # textures were written and resolve
    assert r.materials[0].base_color_tex is not None and not r.materials[0].base_color_tex.missing


def test_obj_warns_when_rigged(tmp_path):
    w = write_obj(meshes.skinned_cylinder(), tmp_path / "s.obj")
    assert any("static" in x for x in w)


def test_texture_search_case_and_extension(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "Textures").mkdir()
    target = tmp_path / "Textures" / "Wood_Diffuse.PNG"
    target.write_bytes(b"x")
    found = find_texture("C:/somewhere/else/wood_diffuse.jpg", tmp_path / "model")
    assert found and found.lower().endswith("wood_diffuse.png")
    assert find_texture("nothing_here.png", tmp_path / "model") is None


def test_obj_polygon_and_negative_indices(tmp_path):
    p = tmp_path / "quad.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf -4/-4 -3/-3 -2/-2 -1/-1\n")
    s = read_obj(p)
    assert s.triangle_count == 2
    m = s.meshes[0]
    assert np.isclose(m.uvs[0][:, 1].max(), 1.0)  # v flipped to top-left origin


def test_world_matrices_compose():
    s = meshes.skinned_cylinder()
    w = s.world_matrices()
    assert np.allclose(w[2][:3, 3], [0, 2, 0])
    t, r, sc = mathutil.decompose(mathutil.compose([1, 2, 3], [0, 0.7071068, 0, 0.7071068], [2, 2, 2]))
    assert np.allclose(t, [1, 2, 3]) and np.allclose(sc, 2) and np.allclose(abs(r[1]), 0.7071068, atol=1e-6)
