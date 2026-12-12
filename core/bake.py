"""Bake the source model's surface into the low-poly atlas.

For each atlas sample: low-poly position + normal → ray to the source surface → interpolate the source
attributes → sample the source materials → shade (AO, relief, metal, emission, light) → average down.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .pieces import LowPiece, SourcePiece
from .raster import dilate, mip_chain, rasterize_uv, sample_bilinear
from .raycast import Tracer
from .scene import Material
from .settings import Settings

log = logging.getLogger(__name__)


@dataclass
class Samples:
    """Per-sample surface data after the high-poly lookup."""
    pix: np.ndarray  # output texel index (y * W + x) at final resolution
    piece: np.ndarray
    position: np.ndarray  # on the source surface
    normal: np.ndarray  # interpolated source normal
    geo_normal: np.ndarray  # source face normal
    uv: np.ndarray  # source UV (zeros when the source has none)
    color: np.ndarray  # source vertex colour (ones when none)
    material: np.ndarray
    face: np.ndarray
    tangent: np.ndarray  # source face tangent (for normal maps)
    bitangent: np.ndarray
    spacing: np.ndarray  # world distance between neighbouring samples (mip selection)


def auto_supersample(size: int) -> int:
    return 4 if size <= 64 else 2 if size <= 512 else 1


def _face_frames(src: SourcePiece) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-face unit normal, tangent and bitangent (from UV derivatives) of a source piece."""
    p = src.positions[src.faces].astype(np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    if src.uvs is None:
        t = np.cross(n, [0.0, 1.0, 0.0])
        t[np.linalg.norm(t, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        return n, t, np.cross(n, t)
    uv = src.uvs[src.faces].astype(np.float64)
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-20, 1e-20, r)
    # glTF UVs have v down, so +v in UV space is -bitangent in tangent space
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    b = -(e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    t -= n * np.sum(t * n, 1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-20)
    b -= n * np.sum(b * n, 1, keepdims=True)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-20)
    return n, t, b


def _lookup(src: SourcePiece, low: LowPiece, tracer: Tracer, tri: np.ndarray, bary: np.ndarray):
    """Map low-poly surface samples to the source surface: returns (source face, barycentrics)."""
    corners = low.faces[tri]
    p = np.einsum("nk,nkd->nd", bary, low.positions[corners])
    n = np.einsum("nk,nkd->nd", bary, low.normals[corners])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    face = np.full(len(p), -1, np.int64)
    sb = np.zeros((len(p), 3))
    todo = np.arange(len(p))
    for scale in (0.02, 0.1, 0.3):
        if len(todo) == 0:
            break
        d = max(src.diag * scale, 1e-5)
        prim, u, v, _ = tracer.intersect(p[todo] + n[todo] * d, -n[todo], 2 * d)
        hit = prim >= 0
        face[todo[hit]] = prim[hit]
        sb[todo[hit]] = np.stack([1 - u[hit] - v[hit], u[hit], v[hit]], 1)
        todo = todo[~hit]
    if len(todo):  # fallback: the source vertex under the nearest low-poly corner
        vtx = low.src_vertex[corners[todo, np.argmax(bary[todo], 1)]]
        face_of_vertex = np.full(len(src.positions), 0, np.int64)
        face_of_vertex[src.faces.ravel()] = np.repeat(np.arange(len(src.faces)), 3)
        f = face_of_vertex[vtx]
        face[todo] = f
        sb[todo] = (src.faces[f] == vtx[:, None]).astype(np.float64)
    return face, sb, len(todo)


def gather_samples(sources: list[SourcePiece], lows: list[LowPiece], width: int, height: int, ss: int) -> Samples:
    """Rasterise every low piece into the supersampled atlas and look up the source surface."""
    W2, H2 = width * ss, height * ss
    parts, fallbacks = [], 0
    for i, (src, low) in enumerate(zip(sources, lows)):
        if len(low.faces) == 0:
            continue
        pix2, tri, bary = rasterize_uv(low.uvs[low.faces], W2, H2)
        if len(pix2) == 0:
            continue
        face, sb, nf = _lookup(src, low, Tracer(src.positions, src.faces), tri, bary)
        fallbacks += nf
        fc = src.faces[face]
        fn, ft, fb = _face_frames(src)
        nrm = np.einsum("nk,nkd->nd", sb, src.normals[fc])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        lp = low.positions[low.faces]
        low_area = float(np.linalg.norm(np.cross(lp[:, 1] - lp[:, 0], lp[:, 2] - lp[:, 0]), axis=1).sum() / 2)
        spacing = np.full(len(pix2), np.sqrt(low_area / max(len(pix2), 1)))
        y, x = pix2 // W2, pix2 % W2
        parts.append(dict(
            pix=(y // ss) * width + x // ss, piece=np.full(len(pix2), i),
            position=np.einsum("nk,nkd->nd", sb, src.positions[fc]), normal=nrm, geo_normal=fn[face],
            uv=np.einsum("nk,nkd->nd", sb, src.uvs[fc]) if src.uvs is not None else np.zeros((len(pix2), 2)),
            color=np.einsum("nk,nkd->nd", sb, src.colors[fc]) if src.colors is not None else np.ones((len(pix2), 4)),
            material=src.face_mats[face], face=face, tangent=ft[face], bitangent=fb[face], spacing=spacing))
    if fallbacks:
        log.info("bake: %d samples used the nearest-vertex fallback", fallbacks)
    if not parts:
        z = np.zeros((0, 3))
        return Samples(np.zeros(0, np.int64), np.zeros(0, np.int64), z, z, z, np.zeros((0, 2)), np.zeros((0, 4)),
                       np.zeros(0, np.int64), np.zeros(0, np.int64), z, z, np.zeros(0))
    return Samples(**{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


class TextureCache:
    """Mip chains of source textures, built on first use."""

    def __init__(self):
        self._chains: dict[int, list] = {}

    def chain(self, tex) -> list | None:
        if tex is None:
            return None
        key = id(tex)
        if key not in self._chains:
            data = tex.load()
            self._chains[key] = mip_chain(data.astype(np.float32)) if data is not None else None
        return self._chains[key]


def _sample_map(cache: TextureCache, tex, uv: np.ndarray, texels_per_sample: np.ndarray) -> np.ndarray | None:
    """Sample a texture at the mip level matching each sample's footprint."""
    chain = cache.chain(tex)
    if chain is None:
        return None
    h, w = chain[0].shape[:2]
    level = np.clip(np.floor(np.log2(np.maximum(texels_per_sample * max(w, h), 1.0))), 0, len(chain) - 1).astype(int)
    out = np.empty((len(uv), chain[0].shape[2]), np.float32)
    for lv in np.unique(level):
        sel = level == lv
        out[sel] = sample_bilinear(chain[lv], uv[sel])
    return out


def _uv_footprint(s: Samples, sources: list[SourcePiece]) -> np.ndarray:
    """Approximate UV distance (0..1 units) covered by one sample, from the source UV/world area ratio."""
    out = np.zeros(len(s.pix))
    for i, src in enumerate(sources):
        sel = s.piece == i
        if not sel.any() or src.uvs is None:
            continue
        p = src.positions[src.faces]
        uv = src.uvs[src.faces]
        wa = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        ua = np.abs(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])
        out[sel] = s.spacing[sel] * np.sqrt(ua.sum() / max(wa.sum(), 1e-20))
    return out


def shade(s: Samples, sources: list[SourcePiece], materials: list[Material], st: Settings) -> np.ndarray:
    """Material sampling + all bake effects. Returns (N, 4) RGBA per sample."""
    cache = TextureCache()
    foot = _uv_footprint(s, sources)
    rgba = np.zeros((len(s.pix), 4), np.float32)
    extra = {k: np.zeros(len(s.pix), np.float32) for k in ("metal", "ao_map", "relief")}
    extra["ao_map"][:] = 1.0
    emis = np.zeros((len(s.pix), 3), np.float32)
    nmap = np.zeros((len(s.pix), 3), np.float32)
    nmap[:, 2] = 1.0
    for mi in np.unique(s.material):
        m = materials[mi] if 0 <= mi < len(materials) else Material()
        sel = np.nonzero(s.material == mi)[0]
        uv, fp = s.uv[sel], foot[sel]
        col = np.tile(np.asarray(m.base_color, np.float32), (len(sel), 1)) * s.color[sel]
        base = _sample_map(cache, m.base_color_tex, uv, fp)
        if base is not None:
            col *= base
        if m.opacity_tex is not None:
            op = _sample_map(cache, m.opacity_tex, uv, fp)
            if op is not None:
                col[:, 3] *= op[:, 0] if op.shape[1] < 4 or np.allclose(op[:, 3], 1) else op[:, 3]
        if m.alpha_mode == "OPAQUE" and m.opacity_tex is None:
            col[:, 3] = 1.0
        rgba[sel] = col
        metal = np.full(len(sel), m.metallic, np.float32)
        mt = _sample_map(cache, m.metallic_tex, uv, fp)
        if mt is not None:
            metal *= mt[:, m.metallic_channel]
        extra["metal"][sel] = metal
        ao = _sample_map(cache, m.occlusion_tex, uv, fp)
        if ao is not None:
            extra["ao_map"][sel] = ao[:, m.occlusion_channel]
        e = np.tile(np.asarray(m.emissive, np.float32), (len(sel), 1))
        et = _sample_map(cache, m.emissive_tex, uv, fp)
        if et is not None:
            e *= et[:, :3]
        emis[sel] = e
        nt = _sample_map(cache, m.normal_tex, uv, fp)
        if nt is not None:
            v = nt[:, :3] * 2 - 1
            v[:, :2] *= m.normal_scale
            nmap[sel] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    from .bake_effects import apply_effects
    return apply_effects(rgba, s, sources, st, extra, emis, nmap)


def bake(sources: list[SourcePiece], lows: list[LowPiece], materials: list[Material], width: int, height: int,
         st: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Bake to (H, W, 4) float RGBA plus the (H, W) mask of texels covered by geometry. Gutters are
    dilated (padding + 2 texels) so that no texel used by filtering is left undefined."""
    ss = st.supersample or auto_supersample(max(width, height))
    s = gather_samples(sources, lows, width, height, ss)
    rgba = shade(s, sources, materials, st)
    n = width * height
    count = np.bincount(s.pix, minlength=n).astype(np.float64)
    out = np.zeros((n, 4))
    for c in range(4):
        out[:, c] = np.bincount(s.pix, weights=rgba[:, c], minlength=n)
    filled = count > 0
    out[filled] /= count[filled, None]
    img = out.reshape(height, width, 4).astype(np.float32)
    filled = filled.reshape(height, width)
    img, _ = dilate(img, filled, st.padding + 2)
    return img, filled
