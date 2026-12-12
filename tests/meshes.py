"""Procedurally generated test models (no binary fixtures needed)."""
from __future__ import annotations

import math

import numpy as np

from core.scene import AnimationClip, Channel, Material, Mesh, Node, Scene, Skin, Texture


def checker_texture(size: int = 64, colors=((0.9, 0.2, 0.1), (0.1, 0.3, 0.9)), cells: int = 8) -> Texture:
    """RGBA checkerboard with a gradient so bakes have something to show."""
    y, x = np.mgrid[0:size, 0:size]
    c = ((x * cells // size + y * cells // size) % 2).astype(bool)
    img = np.where(c[..., None], np.array(colors[0]), np.array(colors[1])) * (0.6 + 0.4 * x[..., None] / size)
    data = np.concatenate([img, np.ones((size, size, 1))], axis=2).astype(np.float32)
    return Texture(data=data, name="checker")


def _grid_mesh(name: str, nu: int, nv: int, fn, closed_u: bool = False) -> Mesh:
    """Mesh from a parametric function fn(u, v) -> (pos, normal) over a (nu+1) x (nv+1) grid."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    pos, nrm = fn(u.ravel(), v.ravel())
    uv = np.stack([u.ravel(), 1 - v.ravel()], 1)
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    tris = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    return Mesh(name=name, positions=pos, indices=tris, normals=nrm, uvs=[uv.astype(np.float32)])


def _remove_degenerate(mesh: Mesh) -> Mesh:
    p = mesh.positions[mesh.indices]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    mesh.indices = mesh.indices[area > 1e-9]
    mesh.face_materials = np.zeros(len(mesh.indices), np.int32)
    return mesh


def cube_mesh(size: float = 1.0, name: str = "cube") -> Mesh:
    """24-vertex cube; each face uses a cell of a 3x2 texture layout."""
    h = size / 2
    faces = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    pos, nrm, uv, tris = [], [], [], []
    for i, (n, t, b) in enumerate(faces):
        n, t, b = map(np.array, (n, t, b))
        cu, cv = (i % 3) / 3, (i // 3) / 2
        base = len(pos)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append((n + su * t + sv * b) * h)
            nrm.append(n)
            uv.append((cu + (su + 1) / 2 / 3, cv + (1 - (sv + 1) / 2) / 2))
        tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return Mesh(name=name, positions=np.array(pos), indices=np.array(tris), normals=np.array(nrm),
                uvs=[np.array(uv, np.float32)])


def _single(mesh: Mesh, mat: Material) -> Scene:
    s = Scene(meshes=[mesh], materials=[mat])
    s.nodes.append(Node(name=mesh.name, mesh=0))
    return s


def cube() -> Scene:
    return _single(cube_mesh(), Material(name="cube_mat", base_color_tex=checker_texture()))


def uv_sphere(rings: int = 16, segments: int = 32, radius: float = 1.0) -> Scene:
    def fn(u, v):
        th, ph = v * math.pi, u * 2 * math.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], 1)
        return n * radius, n
    mesh = _remove_degenerate(_grid_mesh("sphere", segments, rings, fn))
    return _single(mesh, Material(name="sphere_mat", base_color_tex=checker_texture()))


def torus(major: int = 48, minor: int = 24, R: float = 1.0, r: float = 0.35) -> Scene:
    def fn(u, v):
        a, b = u * 2 * math.pi, v * 2 * math.pi
        n = np.stack([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)], 1)
        c = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], 1) * R
        return c + n * r, n
    mesh = _grid_mesh("torus", major, minor, fn)
    mesh.indices = mesh.indices[:, ::-1].copy()
    return _single(mesh, Material(name="torus_mat", base_color_tex=checker_texture()))


def cylinder_mesh(radius: float, height: float, segments: int, rings: int, name: str, axis: str = "y") -> Mesh:
    """Open-ended cylinder along +axis from 0 to height, plus caps."""
    def fn(u, v):
        a = u * 2 * math.pi
        n = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], 1)
        p = n * radius
        p[:, 1] = v * height
        return p, n
    side = _grid_mesh(name, segments, rings, fn)
    # caps: fan around a centre vertex
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ring = np.stack([np.cos(a) * radius, np.zeros_like(a), np.sin(a) * radius], 1)
    pos, nrm, uv, tris = [side.positions], [side.normals], [side.uvs[0]], [side.indices]
    off = len(side.positions)
    for y, ny in ((0.0, -1.0), (height, 1.0)):
        r = ring.copy()
        r[:, 1] = y
        pos += [np.array([[0, y, 0]]), r]
        nrm.append(np.tile([0, ny, 0], (segments + 1, 1)))
        uv.append(np.concatenate([[[0.5, 0.5]], 0.5 + 0.5 * np.stack([np.cos(a), np.sin(a)], 1)]))
        k = np.arange(segments)
        f = np.stack([np.full(segments, off), off + 1 + k, off + 1 + (k + 1) % segments], 1)
        tris.append(f if ny > 0 else f[:, ::-1])
        off += segments + 1
    m = Mesh(name=name, positions=np.concatenate(pos), indices=np.concatenate(tris)[:, ::-1],
             normals=np.concatenate(nrm), uvs=[np.concatenate(uv).astype(np.float32)])
    if axis == "x":  # rotate so the cylinder axis is X (wheels)
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float32)
        m.positions = m.positions @ rot.T
        m.normals = m.normals @ rot.T
    return m


def car() -> Scene:
    """Body + 4 separate wheel pieces (5 nodes). Wheel nodes sit at the wheel centres."""
    body = cube_mesh(1.0, "body")
    body.positions *= np.array([1.6, 0.5, 3.0], np.float32)
    body.positions[:, 1] += 0.55
    s = Scene(materials=[Material(name="paint", base_color_tex=checker_texture()),
                         Material(name="tyre", base_color=(0.1, 0.1, 0.1, 1.0))])
    s.meshes.append(body)
    s.nodes.append(Node(name="body", mesh=0))
    for i, (x, z) in enumerate(((-0.85, -1.0), (0.85, -1.0), (-0.85, 1.0), (0.85, 1.0))):
        w = cylinder_mesh(0.3, 0.2, 12, 1, f"wheel{i}", axis="x")
        w.positions[:, 0] -= 0.1  # centre the wheel on its node
        w.face_materials = np.ones(len(w.indices), np.int32)
        s.meshes.append(w)
        s.nodes.append(Node(name=f"wheel{i}", mesh=len(s.meshes) - 1, translation=np.array([x, 0.3, z])))
    return s


def fence_texture(size: int = 64, bars: int = 8) -> Texture:
    """Brown vertical slats with fully transparent gaps."""
    y, x = np.mgrid[0:size, 0:size]
    solid = ((x * bars // size) % 2 == 0) | (y < size // 8) | (y >= size - size // 8)
    rgb = np.broadcast_to(np.array([0.55, 0.35, 0.15]), (size, size, 3)) * (0.8 + 0.2 * (y[..., None] / size))
    data = np.concatenate([rgb, solid[..., None].astype(float)], 2).astype(np.float32)
    return Texture(data=data, name="fence")


def fence() -> Scene:
    """A 2 x 1 plane with an alpha-cutout slat texture."""
    pos = np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    mesh = Mesh(name="fence", positions=pos, indices=np.array([[0, 1, 2], [0, 2, 3]]),
                normals=np.tile([0, 0, 1], (4, 1)).astype(np.float32),
                uvs=[np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)])
    return _single(mesh, Material(name="fence_mat", base_color_tex=fence_texture(), alpha_mode="MASK",
                                  alpha_cutoff=0.5, double_sided=True))


def skinned_cylinder() -> Scene:
    """3-bone cylinder (height 3 along +Y) with a 1 second bend animation clip."""
    mesh = cylinder_mesh(0.3, 3.0, 16, 12, "limb")
    y = mesh.positions[:, 1]
    # bone b covers [b, b+1]; blend linearly across the joints
    w = np.stack([np.clip(1.5 - y, 0, 1), np.clip(1 - np.abs(y - 1.5), 0, 1), np.clip(y - 1.5, 0, 1)], 1)
    w = w / w.sum(1, keepdims=True)
    mesh.joints = np.tile(np.array([0, 1, 2, 0], np.int32), (len(y), 1))
    mesh.weights = np.concatenate([w, np.zeros((len(y), 1))], 1).astype(np.float32)
    s = Scene(meshes=[mesh], materials=[Material(name="skin_mat", base_color_tex=checker_texture())])
    s.nodes += [Node(name="root"), Node(name="mid", parent=0, translation=np.array([0, 1.0, 0])),
                Node(name="tip", parent=1, translation=np.array([0, 1.0, 0])),
                Node(name="limb", mesh=0, skin=0)]
    ibm = np.stack([np.eye(4)] * 3)
    ibm[1, 1, 3], ibm[2, 1, 3] = -1.0, -2.0
    s.skins.append(Skin(joints=[0, 1, 2], inverse_bind=ibm, name="armature"))
    t = np.array([0.0, 0.5, 1.0])
    ang = np.radians([0.0, 45.0, 0.0])
    q = np.stack([np.zeros(3), np.zeros(3), np.sin(ang / 2), np.cos(ang / 2)], 1)
    s.clips.append(AnimationClip(name="bend", channels=[Channel(1, "rotation", t, q), Channel(2, "rotation", t, q)]))
    return s


ALL = {"cube": cube, "sphere": uv_sphere, "torus": torus, "car": car, "fence": fence, "skinned": skinned_cylinder}
