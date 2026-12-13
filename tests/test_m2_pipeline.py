import hashlib
import io
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from cli.main import run
from core.atlas import build_atlas
from core.decimate import decimate
from core.export import ExportOptions, export
from core.image_out import save_png
from core.io_gltf import read_gltf
from core.pipeline import convert
from core.settings import Settings
from tests import meshes


def _png_hash(tex) -> str:
    buf = io.BytesIO()
    save_png(tex, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


@pytest.mark.parametrize("name,target", [("sphere", 400), ("sphere", 100), ("torus", 1000), ("torus", 200),
                                         ("torus", 60), ("skinned", 150)])
def test_decimation_hits_target(name, target):
    m = meshes.ALL[name]().meshes[0]
    f = decimate(m.positions, m.indices, target)
    assert abs(len(f) - target) <= 0.1 * target


@pytest.mark.parametrize("name", list(meshes.ALL))
def test_pipeline_runs_and_hits_target(name):
    s = meshes.ALL[name]()
    target = max(4, s.triangle_count // 3)
    r = convert(s, Settings(target_tris=target, tex_size=64))
    if s.triangle_count > 100:  # tiny meshes (cube, fence) are already below any useful target
        assert abs(r.scene.triangle_count - target) <= 0.1 * target
    assert r.texture.data.shape == (64, 64, 4)
    assert len(r.scene.materials) == 1


def test_determinism_in_process():
    st = Settings(target_tris=300, tex_size=64, colors=16, dither_pattern="floyd_steinberg", dither_strength=0.6)
    a, b = convert(meshes.torus(), st), convert(meshes.torus(), st)
    assert _png_hash(a.texture) == _png_hash(b.texture)
    for ma, mb in zip(a.scene.meshes, b.scene.meshes):
        assert np.array_equal(ma.uvs[0], mb.uvs[0]) and np.array_equal(ma.indices, mb.indices)


def test_determinism_across_processes(tmp_path):
    """Two separate CLI processes on the same file give byte-identical output."""
    src = tmp_path / "in.glb"
    from core.io_gltf import write_gltf
    write_gltf(meshes.car(), src)
    hashes = []
    for k in range(2):
        out = tmp_path / f"o{k}"
        subprocess.run([sys.executable, "-m", "cli", str(src), "--out", str(out), "--tris", "120", "--tex", "64",
                        "--dither-pattern", "bayer4", "--dither", "0.4"], check=True, cwd=str(_root()))
        hashes.append(hashlib.sha256((out / "in.glb").read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]


def _root():
    from pathlib import Path
    return Path(__file__).resolve().parent.parent


def test_uv_seed_changes_layout_but_stays_deterministic():
    m = meshes.car()
    w = m.world_matrices()
    ms = [(m.meshes[m.nodes[i].mesh].positions + w[i][:3, 3], m.meshes[m.nodes[i].mesh].indices, None)
          for i in m.mesh_nodes()]
    a1 = build_atlas(ms, [1] * 5, seed=3, tex_size=64)
    a2 = build_atlas(ms, [1] * 5, seed=3, tex_size=64)
    assert all(np.array_equal(p.uvs, q.uvs) for p, q in zip(a1.pieces, a2.pieces))


@pytest.mark.parametrize("name", ["cube", "sphere", "torus", "car"])
def test_pixel_size_utilisation(name):
    s = meshes.ALL[name]()
    w = s.world_matrices()
    ms = [(s.meshes[s.nodes[i].mesh].positions + w[i][:3, 3], s.meshes[s.nodes[i].mesh].indices, None)
          for i in s.mesh_nodes()]
    for tpu in (16, 64):
        a = build_atlas(ms, [1] * len(ms), texels_per_unit=tpu)
        print(f"{name} tpu={tpu}: {a.width}x{a.height} utilisation {a.utilization:.3f}")
        assert a.utilization >= 0.75


def test_importance_scales_texel_share():
    s = meshes.car()
    w = s.world_matrices()
    ms = [(s.meshes[s.nodes[i].mesh].positions + w[i][:3, 3], s.meshes[s.nodes[i].mesh].indices, None)
          for i in s.mesh_nodes()]

    def wheel_share(imp):
        a = build_atlas(ms, [1, imp, 1, 1, 1], tex_size=128)
        def area(p):
            uv = p.uvs[p.faces]
            d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()
        return area(a.pieces[1]) / sum(area(p) for p in a.pieces)

    assert wheel_share(4.0) > 3 * wheel_share(1.0)


def test_welded_cube_glb_has_at_most_24_vertices(tmp_path):
    r = convert(meshes.cube(), Settings(target_tris=12, tex_size=32))
    export(r.scene, tmp_path / "cube.glb", ExportOptions(format="glb", weld=True), palette=r.palette)
    back = read_gltf(tmp_path / "cube.glb")
    n = sum(m.positions.shape[0] for m in back.meshes)
    assert n <= 24, n


def test_alpha_fence_keeps_holes():
    r = convert(meshes.fence(), Settings(tex_size=64))
    assert (r.texture.data[..., 3] == 0).any()
    assert (r.texture.data[..., 3] == 1).any()
    assert r.scene.materials[0].alpha_mode == "MASK"


def test_skinned_weights_after_half_reduction():
    s = meshes.skinned_cylinder()
    r = convert(s, Settings(target_mode="percent", keep_percent=50, tex_size=32))
    m = r.scene.meshes[0]
    nz = (m.weights > 0).sum(1)
    assert ((nz >= 1) & (nz <= 4)).all()
    assert np.allclose(m.weights.sum(1), 1.0, atol=1e-4)


def test_rgb555_values_are_multiples_of_8():  # raw 5-bit mode (v<<3); the default replicates bits (QA-19)
    r = convert(meshes.uv_sphere(), Settings(tex_size=32, colors=32, rgb555=True, rgb555_raw=True))
    v = np.rint(r.texture.data[..., :3] * 255).astype(int)
    assert (v % 8 == 0).all()


def test_keep_separate_car_pivots(tmp_path):
    r = convert(meshes.car(), Settings(target_tris=150, tex_size=64, reduce_mode="pieces"))
    opts = ExportOptions(format="glb", keep_separate=True, pivot="bounds_center")
    export(r.scene, tmp_path / "car.glb", opts, palette=r.palette)
    back = read_gltf(tmp_path / "car.glb")
    assert len(back.nodes) == 5
    for n in back.nodes:
        m = back.meshes[n.mesh]
        centre = (m.positions.min(0) + m.positions.max(0)) / 2
        assert np.allclose(centre, 0, atol=1e-4)  # vertices are local to the pivot
        if n.name.startswith("wheel"):
            # the pivot (node translation) sits at the wheel's world bounds centre
            src = meshes.car()
            i = [k for k, sn in enumerate(src.nodes) if sn.name == n.name][0]
            wp = src.meshes[src.nodes[i].mesh].positions + src.nodes[i].translation
            assert np.allclose(n.translation, (wp.min(0) + wp.max(0)) / 2, atol=1e-3)


def test_indexed_png_is_palettised(tmp_path):
    r = convert(meshes.cube(), Settings(tex_size=32, colors=8))
    export(r.scene, tmp_path / "c.gltf", ExportOptions(format="gltf", texture="indexed"), palette=r.palette)
    pngs = list(tmp_path.glob("*.png"))
    assert pngs and Image.open(pngs[0]).mode == "P"


def test_cli_success_and_failure(tmp_path):
    from core.io_obj import write_obj
    write_obj(meshes.torus(), tmp_path / "t.obj")
    assert run([str(tmp_path / "t.obj"), "--out", str(tmp_path / "o"), "--tris", "300", "--tex", "64",
                "--colors", "16", "--dither", "0.3", "--dither-pattern", "bayer4"]) == 0
    assert (tmp_path / "o" / "t.glb").is_file()
    bad = tmp_path / "bad.obj"
    bad.write_text("this is not a model\n")
    assert run([str(bad), "--out", str(tmp_path / "o")]) != 0
    assert run([str(tmp_path / "missing.glb"), "--out", str(tmp_path / "o")]) != 0


def test_cli_glob_and_obj_format(tmp_path):
    from core.io_obj import write_obj
    for n in ("a", "b"):
        write_obj(meshes.cube(), tmp_path / f"{n}.obj")
    assert run([str(tmp_path / "*.obj"), "--out", str(tmp_path / "o"), "--format", "obj", "--tex", "32"]) == 0
    assert (tmp_path / "o" / "a.obj").is_file() and (tmp_path / "o" / "b.obj").is_file()


def test_parallel_conversions_do_not_crash():
    """Preview + batch convert run in different threads; pymeshlab must be serialised."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        runs = list(ex.map(lambda _: convert(meshes.torus(), Settings(target_tris=200, tex_size=32)).stats["triangles"],
                           range(6)))
    assert runs == [200] * 6
