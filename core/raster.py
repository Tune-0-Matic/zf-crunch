"""Vectorised helpers: rasterise triangles in UV space, sample textures, dilate into gutters."""
from __future__ import annotations

import numpy as np


def rasterize_uv(uvs: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the texel centres covered by UV triangles.

    uvs: (T, 3, 2) triangle corners in 0..1 UV space (v down). Returns (pixel index y*W+x, triangle id,
    barycentrics (K, 3)) for every covered texel. Where triangles overlap, the later one wins.
    """
    p = uvs.astype(np.float64) * np.array([width, height]) - 0.5  # texel centre at integer coords
    lo = np.floor(p.min(1)).astype(np.int64) + 1
    hi = np.floor(p.max(1)).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [width - 1, height - 1])
    nx = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
    ny = np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    counts = nx * ny
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3))
    tri = np.repeat(np.arange(len(p)), counts)
    local = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    x = lo[tri, 0] + local % nx[tri]
    y = lo[tri, 1] + local // nx[tri]
    a, b, c = p[tri, 0], p[tri, 1], p[tri, 2]
    v0, v1 = b - a, c - a
    v2 = np.stack([x, y], 1) - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    w0 = 1.0 - w1 - w2
    eps = -1e-7
    inside = ok & (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
    pix = (y * width + x)[inside]
    tri = tri[inside]
    bary = np.stack([w0, w1, w2], 1)[inside]
    # keep the last writer per texel, deterministically
    _, last = np.unique(pix[::-1], return_index=True)
    keep = len(pix) - 1 - last
    return pix[keep], tri[keep], bary[keep]


def mip_chain(img: np.ndarray, min_size: int = 1) -> list[np.ndarray]:
    """Box-filtered mip levels (level 0 = the image)."""
    levels = [img]
    while min(levels[-1].shape[:2]) > min_size:
        a = levels[-1]
        h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        if h == 0 or w == 0:
            break
        a = a[:h, :w]
        levels.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
    return levels


def sample_bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample with repeat wrapping. img (H, W, C); uv (N, 2) 0..1 with v down."""
    h, w = img.shape[:2]
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    x0, y0 = x0 % w, y0 % h
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) +
            (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def dilate(rgba: np.ndarray, filled: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray]:
    """Grow filled texels outward by averaging filled 8-neighbours into empty texels, `passes` times.
    Keeps low-res textures from bleeding gutter colour at island edges."""
    img = rgba.copy()
    filled = filled.copy()
    h, w = filled.shape
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for _ in range(passes):
        if filled.all():
            break
        acc = np.zeros_like(img)
        cnt = np.zeros((h, w), np.float32)
        for dy, dx in shifts:
            src = np.zeros((h, w), bool)
            ys = slice(max(dy, 0), h + min(dy, 0))
            yd = slice(max(-dy, 0), h + min(-dy, 0))
            xs = slice(max(dx, 0), w + min(dx, 0))
            xd = slice(max(-dx, 0), w + min(-dx, 0))
            src[yd, xd] = filled[ys, xs]
            shifted = np.zeros_like(img)
            shifted[yd, xd] = img[ys, xs]
            acc += shifted * src[..., None]
            cnt += src
        grow = (~filled) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        filled = filled | grow
    return img, filled
