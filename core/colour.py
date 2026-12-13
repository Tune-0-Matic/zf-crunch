"""Colour adjustment, OKLab palette generation (median cut / k-means), RGB555 snapping, nearest lookup."""
from __future__ import annotations

import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_oklab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (…, 3) 0..1 → OKLab."""
    return np.cbrt(srgb_to_linear(rgb) @ _M1.T) @ _M2.T


def from_oklab(lab: np.ndarray) -> np.ndarray:
    lms = (lab @ np.linalg.inv(_M2).T) ** 3
    return linear_to_srgb(lms @ np.linalg.inv(_M1).T)


def adjust(rgb: np.ndarray, brightness: float = 0.0, contrast: float = 0.0, saturation: float = 0.0) -> np.ndarray:
    """Brightness/contrast/saturation, each -1..1 (0 = unchanged)."""
    out = rgb.astype(np.float64) + brightness * 0.5
    out = (out - 0.5) * (1 + contrast) ** 2 + 0.5 if contrast >= 0 else (out - 0.5) * (1 + contrast) + 0.5
    lum = out @ np.array([0.2126, 0.7152, 0.0722])
    out = lum[..., None] + (out - lum[..., None]) * (1 + saturation)
    return np.clip(out, 0, 1)


def _unique_weighted(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.clip(np.rint(rgb * 255), 0, 255).astype(np.int64)
    key = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    u, counts = np.unique(key, return_counts=True)
    cols = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], 1) / 255.0
    return cols, counts.astype(np.float64)


def median_cut(rgb: np.ndarray, k: int) -> np.ndarray:
    """Deterministic median cut in OKLab. rgb (N, 3) 0..1 → palette (≤k, 3) 0..1."""
    cols, w = _unique_weighted(rgb)
    if len(cols) <= k:
        return cols
    lab = to_oklab(cols)
    boxes = [np.arange(len(cols))]
    while len(boxes) < k:
        # split the box with the largest weighted variance along its widest axis
        scores = []
        for b in boxes:
            if len(b) < 2:
                scores.append(-1.0)
                continue
            var = np.average((lab[b] - np.average(lab[b], axis=0, weights=w[b])) ** 2, axis=0, weights=w[b])
            scores.append(float(var.max() * w[b].sum()))
        i = int(np.argmax(scores))
        if scores[i] <= 0:
            break
        b = boxes.pop(i)
        var = np.var(lab[b], axis=0)
        ax = int(np.argmax(var))
        order = b[np.argsort(lab[b, ax], kind="stable")]
        cw = np.cumsum(w[order])
        cut = int(np.clip(np.searchsorted(cw, cw[-1] / 2), 1, len(order) - 1))
        boxes += [order[:cut], order[cut:]]
    centres = np.array([np.average(lab[b], axis=0, weights=w[b]) for b in boxes])
    return np.clip(from_oklab(centres), 0, 1)


def kmeans(rgb: np.ndarray, k: int, iterations: int = 10) -> np.ndarray:
    """K-means in OKLab, seeded from median cut (so it is deterministic)."""
    cols, w = _unique_weighted(rgb)
    if len(cols) <= k:
        return cols
    lab = to_oklab(cols)
    c = to_oklab(median_cut(rgb, k))
    for _ in range(iterations):
        lbl = nearest(lab, c)
        new = c.copy()
        for j in range(len(c)):
            m = lbl == j
            if m.any():
                new[j] = np.average(lab[m], axis=0, weights=w[m])
        if np.allclose(new, c, atol=1e-6):
            break
        c = new
    return np.clip(from_oklab(c), 0, 1)


def nearest(points: np.ndarray, centres: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """Index of the nearest centre per point (Euclidean), chunked to bound memory."""
    out = np.empty(len(points), np.int64)
    cc = (centres ** 2).sum(1)
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        out[s:s + chunk] = np.argmin(cc[None, :] - 2 * p @ centres.T, axis=1)
    return out


def snap_rgb555(rgb: np.ndarray, raw: bool = False) -> np.ndarray:
    """PS1 15-bit colour, 5 bits per channel, expanded back to 8 bits by bit replication
    ((c5 << 3) | (c5 >> 2): 0..255, so white stays white), or with raw=True as plain c5 << 3 (0..248)."""
    rgb = np.asarray(rgb)
    if raw:
        c5 = np.clip(np.rint(rgb * 255 / 8), 0, 31).astype(np.int64)
        return (c5 << 3) / 255.0
    c5 = np.clip(np.rint(rgb * 31), 0, 31).astype(np.int64)
    return ((c5 << 3) | (c5 >> 2)) / 255.0


def make_palette(rgb: np.ndarray, k: int, method: str = "median_cut", rgb555: bool = False,
                 rgb555_raw: bool = False) -> np.ndarray:
    """Palette from pixels: (≤k, 3) 0..1, unique, sorted by OKLab lightness for stable output."""
    k = int(np.clip(k, 2, 256))
    if len(rgb) == 0:
        return np.zeros((1, 3))
    pal = kmeans(rgb, k) if method == "kmeans" else median_cut(rgb, k)
    return finish_palette(pal, rgb555, rgb555_raw)


def finish_palette(pal: np.ndarray, rgb555: bool, rgb555_raw: bool = False) -> np.ndarray:
    pal = snap_rgb555(pal, rgb555_raw) if rgb555 else np.rint(np.clip(pal, 0, 1) * 255) / 255.0
    pal = np.unique(np.round(pal * 255).astype(np.int64), axis=0) / 255.0
    return pal[np.argsort(to_oklab(pal)[:, 0], kind="stable")]


class PaletteLUT:
    """Nearest palette entry (in OKLab) for every 6-bit-per-channel RGB colour, precomputed once."""

    BITS = 6

    def __init__(self, palette: np.ndarray):
        self.palette = np.asarray(palette, np.float64)
        n = 1 << self.BITS
        g = np.arange(n) / (n - 1)
        grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        self.table = nearest(to_oklab(grid), to_oklab(self.palette))

    def index(self, rgb: np.ndarray) -> np.ndarray:
        n = (1 << self.BITS) - 1
        q = np.clip(np.rint(np.asarray(rgb) * n), 0, n).astype(np.int64)
        return self.table[(q[..., 0] << (2 * self.BITS)) | (q[..., 1] << self.BITS) | q[..., 2]]
