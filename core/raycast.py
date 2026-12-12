"""Thin wrapper over embree (embreex) for batched CPU ray casts."""
from __future__ import annotations

import numpy as np
from embreex import mesh_construction, rtcore_scene

_CHUNK = 1 << 20


class Tracer:
    """Ray caster over one triangle mesh."""

    def __init__(self, positions: np.ndarray, faces: np.ndarray):
        self.scene = rtcore_scene.EmbreeScene()
        self.empty = len(faces) == 0
        if not self.empty:
            mesh_construction.TriangleMesh(self.scene, np.ascontiguousarray(positions, np.float32),
                                           np.ascontiguousarray(faces, np.int32))

    def intersect(self, origins: np.ndarray, dirs: np.ndarray, tfar: np.ndarray | float | None = None):
        """Closest hit per ray: (prim id or -1, u, v, distance)."""
        n = len(origins)
        prim = np.full(n, -1, np.int64)
        u = np.zeros(n, np.float32)
        v = np.zeros(n, np.float32)
        t = np.full(n, np.inf, np.float32)
        if self.empty or n == 0:
            return prim, u, v, t
        far = None if tfar is None else np.broadcast_to(np.asarray(tfar, np.float32), (n,))
        for s in range(0, n, _CHUNK):
            e = min(s + _CHUNK, n)
            kw = {} if far is None else {"dists": np.ascontiguousarray(far[s:e])}
            r = self.scene.run(np.ascontiguousarray(origins[s:e], np.float32),
                               np.ascontiguousarray(dirs[s:e], np.float32), output=1, **kw)
            prim[s:e] = r["primID"]
            u[s:e], v[s:e], t[s:e] = r["u"], r["v"], r["tfar"]
        t[prim < 0] = np.inf
        return prim, u, v, t

    def occluded(self, origins: np.ndarray, dirs: np.ndarray, tfar: np.ndarray | float | None = None) -> np.ndarray:
        """True where the ray hits anything before tfar."""
        n = len(origins)
        out = np.zeros(n, bool)
        if self.empty or n == 0:
            return out
        far = None if tfar is None else np.broadcast_to(np.asarray(tfar, np.float32), (n,))
        for s in range(0, n, _CHUNK):
            e = min(s + _CHUNK, n)
            kw = {} if far is None else {"dists": np.ascontiguousarray(far[s:e])}
            r = self.scene.run(np.ascontiguousarray(origins[s:e], np.float32),
                               np.ascontiguousarray(dirs[s:e], np.float32), query="OCCLUDED", **kw)
            out[s:e] = np.asarray(r) >= 0
        return out


def sphere_directions(n: int) -> np.ndarray:
    """n near-uniform unit directions (Fibonacci sphere), deterministic."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)
