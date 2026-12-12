"""Corner-level attribute handling: crease-split normals and welding corners into shared vertices."""
from __future__ import annotations

import numpy as np

from .scene import Mesh


def weld(corners: dict[str, np.ndarray], tolerances: dict[str, float]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Merge corners whose attributes all match within tolerance.

    corners: name -> (C, k) arrays, C = 3 * triangles. Attributes not in `tolerances` (e.g. skin
    weights) ride along and are taken from the first corner of each vertex. Vertex order follows the
    first corner that uses it, so output is deterministic. Returns (vertex attrs, (C/3, 3) faces).
    """
    keys = [np.rint(corners[n] / tol).astype(np.int64).reshape(len(corners[n]), -1)
            for n, tol in tolerances.items() if n in corners]
    key = np.concatenate(keys, axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first, kind="stable")  # unique ids sorted by first use
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    verts = {n: a[first[order]] for n, a in corners.items()}
    return verts, rank[inverse].reshape(-1, 3)


def crease_normals(pos: np.ndarray, faces: np.ndarray, weld_id: np.ndarray, crease_deg: float = 60.0) -> np.ndarray:
    """Per-corner normals: area-weighted average of the faces around the same position whose normals are
    within crease_deg of this corner's face. Smooth across UV seams, hard across sharp edges."""
    p = pos[faces].astype(np.float64)
    fa = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    fu = fa / np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-20)
    key = weld_id[faces].ravel()
    cface = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    size = np.diff(np.r_[start, len(ks)])
    gsize = np.repeat(size, size)  # group size per sorted corner
    gstart = np.repeat(start, size)
    # all (i, j) corner pairs within each position group
    i = np.repeat(np.arange(len(ks)), gsize)
    j = gstart[i] + (np.arange(len(i)) - np.repeat(np.cumsum(gsize) - gsize, gsize))
    fi, fj = cface[order[i]], cface[order[j]]
    ok = np.sum(fu[fi] * fu[fj], 1) >= np.cos(np.radians(crease_deg)) - 1e-6
    acc = np.zeros((len(ks), 3))
    np.add.at(acc, i[ok], fa[fj[ok]])
    out = np.empty((len(key), 3))
    out[order] = acc
    bad = np.linalg.norm(out, axis=1) < 1e-20
    out[bad] = fu[cface[bad]]
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def weld_mesh(mesh: Mesh, pos_tol: float = 1e-5, keep_seams: bool = True) -> Mesh:
    """Export weld: merge vertices sharing position + UV + normal (within tolerance). UV seams and hard
    edges stay split. pos_tol is relative to the mesh size."""
    c = mesh.indices.ravel()
    diag = float(np.linalg.norm(np.ptp(mesh.positions, axis=0))) or 1.0
    corners = {"positions": mesh.positions[c], "normals": mesh.ensure_normals()[c]}
    tol = {"positions": pos_tol * diag, "normals": 1e-3}
    for k, uv in enumerate(mesh.uvs):
        corners[f"uv{k}"] = uv[c]
        tol[f"uv{k}"] = 1e-5 if keep_seams else 1e9
    if mesh.colors is not None:
        corners["colors"] = mesh.colors[c]
        tol["colors"] = 1e-3
    if mesh.joints is not None:
        corners["joints"] = mesh.joints[c]
        corners["weights"] = mesh.weights[c]
        tol["joints"] = 1
        tol["weights"] = 1e-4
    verts, faces = weld(corners, tol)
    return Mesh(name=mesh.name, positions=verts["positions"], indices=faces, normals=verts["normals"],
                uvs=[verts[f"uv{k}"] for k in range(len(mesh.uvs))], colors=verts.get("colors"),
                face_materials=mesh.face_materials.copy(), joints=verts.get("joints"), weights=verts.get("weights"))
