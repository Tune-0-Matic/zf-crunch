"""Lighting-style effects baked into the colour: ray AO + map AO, normal-map relief, directional light,
metal darkening and emission. All shading uses the ORIGINAL model's normals (plus its normal map)."""
from __future__ import annotations

import numpy as np

from .pieces import SourcePiece
from .raycast import Tracer
from .settings import Settings

DEFAULT_LIGHT = np.array([0.35, 0.8, 0.5]) / np.linalg.norm([0.35, 0.8, 0.5])


def light_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector towards the light. Azimuth 0 = +Z (front), 90 = +X; elevation 90 = straight down."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def _hemisphere_dirs(normals: np.ndarray, count: int) -> np.ndarray:
    """(N, count, 3) cosine-weighted directions around each normal. A fixed stratified pattern is
    rotated per sample by a hash of its index, so the result is deterministic and banding-free."""
    k = np.arange(count) + 0.5
    r = np.sqrt(k / count)
    phi0 = k * np.pi * (3 - np.sqrt(5))
    rot = (np.arange(len(normals)) * 0.618034 % 1.0) * 2 * np.pi
    phi = phi0[None, :] + rot[:, None]
    local = np.stack([r[None] * np.cos(phi), r[None] * np.sin(phi),
                      np.broadcast_to(np.sqrt(1 - r * r)[None], phi.shape)], -1)
    n = normals
    a = np.where(np.abs(n[:, :1]) > 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(n, a)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(n, t)
    return local[..., :1] * t[:, None] + local[..., 1:2] * b[:, None] + local[..., 2:] * n[:, None]


def ray_ao(positions: np.ndarray, normals: np.ndarray, geo_normals: np.ndarray, sources: list[SourcePiece],
           rays: int) -> np.ndarray:
    """Fraction of unoccluded hemisphere per point, against all source pieces together."""
    allp = np.concatenate([s.positions for s in sources])
    offs = np.cumsum([0] + [len(s.positions) for s in sources[:-1]])
    allf = np.concatenate([s.faces + o for s, o in zip(sources, offs)])
    diag = float(np.linalg.norm(np.ptp(allp, axis=0)))
    tracer = Tracer(allp, allf)
    # flip shading normals that point into the face (bad source normals)
    n = np.where(np.sum(normals * geo_normals, 1, keepdims=True) < 0, geo_normals, normals)
    d = _hemisphere_dirs(n, rays)
    o = np.repeat(positions + geo_normals * diag * 1e-3, rays, axis=0)
    hit = tracer.occluded(o, d.reshape(-1, 3), diag * 0.2)
    return 1.0 - hit.reshape(-1, rays).mean(1)


def apply_effects(rgba: np.ndarray, s, sources: list[SourcePiece], st: Settings, extra: dict,
                  emissive: np.ndarray, nmap: np.ndarray) -> np.ndarray:
    """Combine the sampled material channels into the final per-sample colour."""
    rgb = rgba[:, :3].astype(np.float64)
    n = s.normal
    # normal-mapped shading normal in world space
    nw = nmap[:, :1] * s.tangent + nmap[:, 1:2] * s.bitangent + nmap[:, 2:3] * n
    nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
    light = light_direction(st.light_azimuth, st.light_elevation) if st.light_enabled else DEFAULT_LIGHT
    if st.occlusion > 0 and len(rgb):
        # one ray-AO evaluation per output texel (first sample of each), shared by its subsamples
        uniq, first, inv = np.unique(s.pix, return_index=True, return_inverse=True)
        ao = ray_ao(s.position[first], n[first], s.geo_normal[first], sources, max(st.ao_rays, 4))[inv.reshape(-1)]
        occ = ao * extra["ao_map"]
        rgb *= (1 - st.occlusion + st.occlusion * occ)[:, None]
    if st.relief > 0:
        delta = np.sum(nw * light, 1) - np.sum(n * light, 1)
        rgb *= np.clip(1 + st.relief * 1.5 * delta, 0, 2)[:, None]
    if st.light_enabled and st.light_strength > 0:
        lam = np.clip(np.sum(nw * light, 1), 0, 1)
        rgb *= (1 - st.light_strength + st.light_strength * (0.35 + 0.9 * lam))[:, None]
    if st.metal_darken > 0:
        rgb *= (1 - 0.6 * st.metal_darken * extra["metal"])[:, None]
    if st.emission > 0:
        rgb += emissive * st.emission
    out = rgba.copy()
    out[:, :3] = np.clip(rgb, 0, 1)
    return out
