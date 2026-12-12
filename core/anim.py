"""Animation evaluation and CPU skinning (used by the preview viewport)."""
from __future__ import annotations

import numpy as np

from . import mathutil
from .scene import AnimationClip, Mesh, Scene


def _sample(times: np.ndarray, values: np.ndarray, t: float, path: str, interpolation: str) -> np.ndarray:
    if len(times) == 1 or t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    i = int(np.searchsorted(times, t, side="right") - 1)
    if interpolation == "STEP":
        return values[i]
    f = (t - times[i]) / max(times[i + 1] - times[i], 1e-12)
    if path == "rotation":
        return mathutil.quat_slerp(values[i][None], values[i + 1][None], np.array([f]))[0]
    return values[i] + (values[i + 1] - values[i]) * f


def local_matrices(scene: Scene, clip: AnimationClip | None, t: float) -> list[np.ndarray]:
    """Every node's local matrix at time t (rest pose where the clip has no channel)."""
    trs = [[n.translation, n.rotation, n.scale] for n in scene.nodes]
    if clip is not None:
        slot = {"translation": 0, "rotation": 1, "scale": 2}
        for c in clip.channels:
            if 0 <= c.node < len(trs):
                trs[c.node][slot[c.path]] = _sample(np.asarray(c.times), np.asarray(c.values), t, c.path, c.interpolation)
    return [mathutil.compose(*x) for x in trs]


def world_matrices(scene: Scene, clip: AnimationClip | None, t: float) -> list[np.ndarray]:
    local = local_matrices(scene, clip, t)
    out: list = [None] * len(local)

    def get(i: int) -> np.ndarray:
        if out[i] is None:
            p = scene.nodes[i].parent
            out[i] = local[i] if p < 0 else get(p) @ local[i]
        return out[i]

    for i in range(len(local)):
        get(i)
    return out


def skin_mesh(mesh: Mesh, joint_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear blend skinning: (N, 3) positions and normals for (J, 4, 4) joint matrices."""
    m = np.einsum("nk,nkij->nij", mesh.weights.astype(np.float64), joint_mats[mesh.joints])
    p = np.einsum("nij,nj->ni", m[:, :3, :3], mesh.positions) + m[:, :3, 3]
    nrm = np.einsum("nij,nj->ni", m[:, :3, :3], mesh.ensure_normals())
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32), nrm.astype(np.float32)


def posed_meshes(scene: Scene, clip: AnimationClip | None, t: float) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """(world positions, world normals, mesh index) for every mesh node at time t."""
    world = world_matrices(scene, clip, t)
    out = []
    for i in scene.mesh_nodes():
        n = scene.nodes[i]
        mesh = scene.meshes[n.mesh]
        if n.skin is not None and mesh.joints is not None and n.skin < len(scene.skins):
            sk = scene.skins[n.skin]
            jm = np.stack([world[j] @ sk.inverse_bind[k] for k, j in enumerate(sk.joints)])
            p, nr = skin_mesh(mesh, jm)
        else:
            p = mathutil.transform_points(world[i], mesh.positions)
            nr = mathutil.transform_normals(world[i], mesh.ensure_normals())
        out.append((p, nr, n.mesh))
    return out
