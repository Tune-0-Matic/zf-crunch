"""One shared UV atlas for all pieces, built with xatlas. Deterministic for a given input + seed."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import xatlas

log = logging.getLogger(__name__)


@dataclass
class AtlasPiece:
    xref: np.ndarray  # (W,) index of the input vertex each atlas vertex came from
    faces: np.ndarray  # (F, 3) into the atlas vertices
    uvs: np.ndarray  # (W, 2) 0..1, v down (texel row = v * height)


@dataclass
class Atlas:
    pieces: list
    width: int
    height: int
    utilization: float


def _chart_variants(seed: int) -> list[tuple[float, float, float]]:
    """(max_cost, max_chart_area as a share of surface area, roundness) attempts; the best packing wins.
    The seed rotates the order, so ties between equal-utilisation layouts resolve differently per seed."""
    variants = [(2.0, 0.0, 0.01), (1.0, 0.0, 0.01), (2.0, 0.05, 0.5), (4.0, 0.0, 0.01), (1.0, 0.15, 0.5)]
    k = seed % len(variants)
    return variants[k:] + variants[:k]


def _run(meshes: list, order: list[int], tpu: float, padding: int, max_cost: float, area_frac: float, roundness: float,
         uv_input: bool):
    atlas = xatlas.Atlas()
    for i in order:
        pos, faces, uvs = meshes[i]
        if uv_input:
            atlas.add_uv_mesh(uvs.astype(np.float32), faces.astype(np.uint32))
        else:
            atlas.add_mesh(pos.astype(np.float32), faces.astype(np.uint32))
    co = xatlas.ChartOptions()
    co.max_cost = max_cost
    co.fix_winding = True
    co.roundness_weight = roundness
    if area_frac:
        co.max_chart_area = area_frac * sum(_area(p, f) for p, f, _ in meshes)
    po = xatlas.PackOptions()
    po.texels_per_unit = float(tpu)
    po.resolution = 0
    po.padding = int(padding)
    po.bruteForce = True
    po.rotate_charts = True
    po.blockAlign = False
    atlas.generate(co, po)
    return atlas


def _collect(atlas, order: list[int], n: int) -> list:
    out = [None] * n
    for slot, i in enumerate(order):
        vm, ix, uv = atlas.get_mesh(slot)
        out[i] = AtlasPiece(xref=vm.astype(np.int64), faces=ix.reshape(-1, 3).astype(np.int64), uvs=uv.astype(np.float32))
    return out


def build_atlas(meshes: list, importance: list[float], seed: int = 0, tex_size: int = 128,
                texels_per_unit: float | None = None, padding: int = 1, existing_uvs: bool = False) -> Atlas:
    """Pack all pieces into one atlas.

    meshes: list of (positions (V,3), faces (F,3), uvs (V,2) or None) per piece.
    importance: per-piece texel density multiplier (scales the piece before charting).
    texels_per_unit: Pixel Size mode (atlas size derives from it); None = fit into tex_size.
    existing_uvs: repack the given UV islands instead of unwrapping (Preserve original UVs).
    """
    n = len(meshes)
    scaled = []
    for (pos, faces, uvs), imp in zip(meshes, importance):
        if existing_uvs:  # xatlas measures UV islands in UV units: importance scales them instead
            scaled.append((pos, faces, uvs * imp))
        else:
            scaled.append((pos * float(imp), faces, uvs))
    order = list(np.random.default_rng(seed).permutation(n)) if seed else list(range(n))
    order = [int(i) for i in order]
    tpu = texels_per_unit or _estimate_tpu(scaled, tex_size, existing_uvs)
    best = None
    for max_cost, area_frac, roundness in _chart_variants(seed)[: 1 if existing_uvs else None]:
        atlas = _run(scaled, order, tpu, padding, max_cost, area_frac, roundness, existing_uvs)
        util = float(np.ravel(atlas.utilization)[0])
        if atlas.atlas_count == 1 and (best is None or util > best[0] + 1e-9):
            best = (util, atlas, max_cost, area_frac, roundness)
    if best is not None and texels_per_unit is None:
        best = _fit(scaled, order, tex_size, padding, best, tpu, existing_uvs)
    if best is None:
        raise RuntimeError("UV atlas packing failed")
    atlas = best[1]
    util = float(np.ravel(atlas.utilization)[0])  # chart texels / packed block area
    pieces = _collect(atlas, order, n)
    w, h = atlas.width, atlas.height
    if texels_per_unit is None:
        fx, fy = _stretch(w, h, tex_size)
        for p in pieces:
            p.uvs = p.uvs * np.array([w * fx / tex_size, h * fy / tex_size], np.float32)
        util = min(1.0, util * w * h * fx * fy / float(tex_size * tex_size))
        w = h = tex_size
    log.info("atlas %dx%d, utilisation %.1f%%", w, h, util * 100)
    return Atlas(pieces=pieces, width=int(w), height=int(h), utilization=util)


def _stretch(w: int, h: int, size: int, max_aniso: float = 1.5) -> tuple[float, float]:
    """Scale factors that spread a packed w x h block over a size x size texture. A non-square block is
    stretched along its short side, but texels never get more than max_aniso:1 out of square."""
    fx, fy = size / w, size / h
    lo = min(fx, fy)
    return min(fx, lo * max_aniso), min(fy, lo * max_aniso)


def _area(p: np.ndarray, faces: np.ndarray) -> float:
    p = np.concatenate([p, np.zeros((len(p), 1))], 1) if p.shape[1] == 2 else p
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def _estimate_tpu(meshes: list, size: int, uv_input: bool) -> float:
    """Texels per unit that would fill about 70% of a size x size atlas."""
    area = 0.0
    for pos, faces, uvs in meshes:
        p = uvs if uv_input else pos
        area += _area(p, faces)
    return size * np.sqrt(0.7 / max(area, 1e-12))


def _fit(meshes, order, size, padding, best, tpu, uv_input):
    """Rescale texels-per-unit until the packed block just fits in size x size (few re-packs)."""
    _, atlas, max_cost, area_frac, roundness = best
    fitted = None
    for _ in range(5):
        span = max(atlas.width, atlas.height)
        if span <= size and atlas.atlas_count == 1:
            fitted = atlas
            if span > size * 0.96:
                break
        tpu *= (size / span) * (0.99 if span > size else 1.0)
        atlas = _run(meshes, order, tpu, padding, max_cost, area_frac, roundness, uv_input)
    return (0.0, fitted or atlas, max_cost, area_frac, roundness)  # an overflowing last try is shrunk by _stretch
