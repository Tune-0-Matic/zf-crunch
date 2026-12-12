import time

import numpy as np

from core.bake import bake
from core.pipeline import build_low, convert, gather, reduce, remove_hidden_faces
from core.scene import Material, Mesh, Node, Scene, Texture
from core.settings import Settings
from tests import meshes


def _flat(rgb=(0.8, 0.8, 0.8), **mat) -> Material:
    return Material(name="m", base_color=(*rgb, 1.0), **mat)


def _plane_with_box() -> Scene:
    """A ground plane with a cube standing on it: AO must darken the plane around the cube."""
    plane = meshes.cube_mesh(1.0, "ground")
    plane.positions *= np.array([4.0, 0.02, 4.0], np.float32)
    box = meshes.cube_mesh(1.0, "box")
    box.positions[:, 1] += 0.51
    s = Scene(meshes=[plane, box], materials=[_flat()])
    s.nodes += [Node("ground", mesh=0), Node("box", mesh=1)]
    return s


def _mean(r) -> float:
    a = r.texture.data
    return float(a[..., :3][a[..., 3] > 0].mean())


def _bake(scene, st):
    sources = gather(scene, st)
    lows, atlas = build_low(sources, reduce(sources, st), st)
    img, filled = bake(sources, lows, scene.materials, atlas.width, atlas.height, st)
    return img, filled


def test_ray_ao_darkens_contact_areas():
    s = _plane_with_box()
    plain = _bake(s, Settings(tex_size=64, occlusion=0.0))[0][..., :3]
    ao = _bake(s, Settings(tex_size=64, occlusion=1.0))[0][..., :3]
    assert ao.mean() < plain.mean() - 0.01
    assert (ao <= plain + 1e-6).all()  # AO only ever darkens


def test_ao_speed_5k_tris_256px():
    s = meshes.uv_sphere(rings=50, segments=52)
    st0 = Settings(target_tris=6000, tex_size=256, occlusion=0.0)
    st1 = Settings(target_tris=6000, tex_size=256, occlusion=1.0)
    sources = gather(s, st0)
    lows, atlas = build_low(sources, reduce(sources, st0), st0)
    def best(st) -> float:  # best of 3: the full suite runs Blender subprocesses alongside
        times = []
        for _ in range(3):
            t = time.perf_counter()
            bake(sources, lows, s.materials, atlas.width, atlas.height, st)
            times.append(time.perf_counter() - t)
        return min(times)
    extra = best(st1) - best(st0)
    assert extra < 1.0, f"AO took {extra:.2f}s"


def test_map_ao_is_used():
    s = meshes.cube()
    ao = np.zeros((8, 8, 4), np.float32)
    ao[..., 3] = 1
    ao[:, :4, 0] = 0.0
    ao[:, 4:, 0] = 1.0
    s.materials[0].occlusion_tex = Texture(data=ao)
    with_map = _bake(s, Settings(tex_size=32, occlusion=1.0))[0]
    s.materials[0].occlusion_tex = None
    without = _bake(s, Settings(tex_size=32, occlusion=1.0))[0]
    assert with_map[..., :3].mean() < without[..., :3].mean() - 0.05


def _bumpy_normal_map(n=32) -> Texture:
    y, x = np.mgrid[0:n, 0:n] / n
    nx = 0.6 * np.sin(x * 2 * np.pi * 4)
    v = np.stack([nx, np.zeros_like(nx), np.ones_like(nx)], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return Texture(data=np.concatenate([v * 0.5 + 0.5, np.ones((n, n, 1))], -1).astype(np.float32))


def test_relief_turns_normal_map_into_shading():
    s = meshes.cube()
    s.materials = [_flat(normal_tex=_bumpy_normal_map())]
    flat = _bake(s, Settings(tex_size=64, relief=0.0))
    relief = _bake(s, Settings(tex_size=64, relief=1.0))
    m = flat[1]
    assert flat[0][m][:, 0].std() < 1e-3
    assert relief[0][m][:, 0].std() > 0.03


def test_metal_darkens_and_emission_adds():
    s = meshes.cube()
    s.materials = [_flat(metallic=1.0)]
    metal = _bake(s, Settings(tex_size=16, metal_darken=1.0))
    plain = _bake(s, Settings(tex_size=16, metal_darken=0.0))
    assert metal[0][metal[1]][:, 0].mean() < plain[0][plain[1]][:, 0].mean() - 0.2
    s.materials = [_flat(rgb=(0, 0, 0), emissive=(1.0, 0.2, 0.0))]
    em = _bake(s, Settings(tex_size=16, emission=1.0))
    px = em[0][em[1]]
    assert px[:, 0].mean() > 0.9 and px[:, 2].mean() < 0.05


def test_directional_light_uses_original_normals():
    s = meshes.uv_sphere()
    s.materials = [_flat()]
    st = Settings(target_tris=200, tex_size=64, light_enabled=True, light_azimuth=0, light_elevation=90,
                  light_strength=1.0)
    sources = gather(s, st)
    lows, atlas = build_low(sources, reduce(sources, st), st)
    img, filled = bake(sources, lows, s.materials, atlas.width, atlas.height, st)
    # sample the texture at the top-most and bottom-most low-poly vertices
    lp = lows[0]
    top, bot = lp.uvs[np.argmax(lp.positions[:, 1])], lp.uvs[np.argmin(lp.positions[:, 1])]
    px = lambda uv: img[min(int(uv[1] * 64), 63), min(int(uv[0] * 64), 63), 0]
    assert px(top) > px(bot) + 0.3


def test_separate_opacity_mask_makes_holes():
    s = meshes.cube()
    mask = np.ones((16, 16, 4), np.float32)
    mask[::2, :, :3] = 0.0  # stripes of zero opacity in R
    s.materials[0].opacity_tex = Texture(data=mask)
    s.materials[0].alpha_mode = "MASK"
    r = convert(s, Settings(tex_size=64))
    assert (r.texture.data[..., 3] == 0).any()


def test_dilation_fills_gutters_on_tiny_textures():
    """Very low-poly + very low-res is the classic bleed case: no texel next to an island may stay empty."""
    s = meshes.cube()
    s.materials = [_flat(rgb=(1.0, 0.0, 0.0))]
    for size in (8, 16):
        img, filled = _bake(s, Settings(tex_size=size, padding=1))
        near = np.zeros_like(filled)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(np.roll(filled, dy, 0), dx, 1)
        assert (img[near][:, 0] > 0.9).all(), size


def test_hidden_faces_removed():
    outer = meshes.cube_mesh(2.0, "outer")
    inner = meshes.cube_mesh(0.5, "inner")
    s = Scene(meshes=[outer, inner], materials=[_flat()])
    s.nodes += [Node("outer", mesh=0), Node("inner", mesh=1)]
    sources = gather(s, Settings())
    removed = remove_hidden_faces(sources)
    assert removed == 12
    assert len(sources[0].faces) == 12 and len(sources[1].faces) == 0


def test_hidden_faces_skipped_for_rigged_and_transparent():
    r = convert(meshes.skinned_cylinder(), Settings(tex_size=16, remove_hidden=True))
    assert any("disabled for rigged" in w for w in r.warnings)
    r = convert(meshes.fence(), Settings(tex_size=16, remove_hidden=True))
    assert any("transparent" in w for w in r.warnings)
