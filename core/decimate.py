"""Quadric edge-collapse decimation (pymeshlab) that tracks which source vertex each output vertex is.

With optimalplacement off, every surviving vertex is an original vertex. Its index rides through the
collapse in pymeshlab's per-vertex quality, so weights/colours/UVs transfer exactly afterwards.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
import pymeshlab

log = logging.getLogger(__name__)
_MESHLAB = threading.Lock()  # pymeshlab is not thread-safe: two collapses at once crash the process


def weld_key(positions: np.ndarray, uvs: np.ndarray | None = None, tol: float = 1e-6,
             group: np.ndarray | None = None) -> np.ndarray:
    """Representative index per vertex: vertices sharing a position (and UV, when given) map to the
    lowest-index member of their group. Stable and deterministic."""
    diag = float(np.linalg.norm(np.ptp(positions, axis=0))) if len(positions) else 1.0
    q = np.rint(positions / max(diag * tol, 1e-12)).astype(np.int64)
    if uvs is not None:
        q = np.concatenate([q, np.rint(uvs / 1e-6).astype(np.int64)], axis=1)
    if group is not None:
        q = np.concatenate([q, group.astype(np.int64)[:, None]], axis=1)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return first[inverse.reshape(-1)]


def _collapse(pos: np.ndarray, faces: np.ndarray, ids: np.ndarray, target: int, keep_border: bool) -> tuple:
    with _MESHLAB:
        return _collapse_locked(pos, faces, ids, target, keep_border)


def _collapse_locked(pos: np.ndarray, faces: np.ndarray, ids: np.ndarray, target: int, keep_border: bool) -> tuple:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=pos.astype(np.float64), face_matrix=faces.astype(np.int32),
                               v_scalar_array=ids.astype(np.float64)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target), optimalplacement=False, preserveboundary=keep_border,
        boundaryweight=2.0, preservenormal=True, planarquadric=True, qualitythr=0.3, autoclean=True)
    m = ms.current_mesh()
    return m.vertex_scalar_array().astype(np.int64), m.face_matrix().astype(np.int64)


def decimate(positions: np.ndarray, faces: np.ndarray, target: int, uvs: np.ndarray | None = None,
             group: np.ndarray | None = None) -> np.ndarray:
    """Reduce a triangle soup to about `target` faces.

    positions/faces: source mesh. uvs: when given, UV seams are kept (vertices are only welded where
    position AND uv match, and borders are preserved, so seams cannot open or move).
    group: optional per-vertex group id (pieces); vertices of different groups are never welded.
    Returns (K, 3) faces that index the ORIGINAL positions array.
    """
    faces = np.asarray(faces, np.int64)
    if target >= len(faces) or len(faces) == 0:
        return faces.copy()
    pos = positions
    rep = weld_key(pos, uvs, group=group)
    used = np.unique(rep)
    wf = np.searchsorted(used, rep[faces])
    wf = wf[(wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 0] != wf[:, 2])]
    # shortcut: preserve-UV mode locks seams as borders, so seam-heavy meshes stop above target;
    # pymeshlab's texture-aware collapse needs per-wedge texture ids its Python API cannot set.
    keep_border = uvs is not None
    goal = int(target)
    out_ids, out_f = used, wf
    for _ in range(4):  # quadric collapse can stop short (borders, autoclean); push the goal down
        ids, f = _collapse(np.asarray(pos)[used], wf, used, goal, keep_border)
        out_ids, out_f = ids, f
        if len(f) <= target * 1.1:
            break
        goal = max(4, int(goal * target / len(f)))
    result = out_ids[out_f]
    log.debug("decimate %d -> %d faces (target %d)", len(faces), len(result), target)
    return result


def split_budget(tri_counts: list[int], total: int, overrides: dict[int, int] | None = None,
                 floor: int = 12) -> list[int]:
    """Share a triangle budget between pieces in proportion to their triangle counts.
    overrides maps piece index -> fixed target. Small pieces keep at least `floor` (or all) faces."""
    overrides = overrides or {}
    counts = np.array(tri_counts, np.float64)
    out = np.zeros(len(counts), np.int64)
    free = [i for i in range(len(counts)) if i not in overrides]
    for i, t in overrides.items():
        out[i] = min(int(t), int(counts[i]))
    remaining = max(total - int(out.sum()), 0)
    free = np.array(free, np.int64)
    if len(free):
        lo = np.minimum(counts[free], floor)  # small pieces keep at least this
        fixed = np.zeros(len(free), bool)
        for _ in range(len(free)):  # pieces whose share falls under their floor get the floor
            budget = remaining - lo[fixed].sum()
            rest = counts[free][~fixed]
            share = np.zeros(len(free))
            share[~fixed] = rest / max(rest.sum(), 1) * max(budget, 0)
            newly = ~fixed & (share < lo)
            if not newly.any():
                break
            fixed |= newly
        share[fixed] = lo[fixed]
        out[free] = np.minimum(np.floor(share), counts[free]).astype(np.int64)
    return out.tolist()


def recommended_min_tris(bone_count: int, vertex_count: int) -> int:
    """Rough floor for rigged meshes: about 2 edge loops of 8 sides around each bone, never below 1%
    of the source density. Below this, joints stop bending cleanly."""
    return int(max(bone_count * 32, vertex_count * 0.02, 64))
