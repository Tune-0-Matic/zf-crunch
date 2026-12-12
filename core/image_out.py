"""Writing baked textures to PNG (RGBA or indexed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .scene import Texture


def to_uint8(data: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(data * 255.0), 0, 255).astype(np.uint8)


def nearest_index(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Palette index per colour: exact match through packed keys, nearest (RGB) for the rest."""
    pal = np.asarray(palette, np.int64)
    pk = (pal[:, 0] << 16) | (pal[:, 1] << 8) | pal[:, 2]
    order = np.argsort(pk, kind="stable")
    keys, inv = np.unique((rgb[:, 0].astype(np.int64) << 16) | (rgb[:, 1].astype(np.int64) << 8) | rgb[:, 2],
                          return_inverse=True)
    pos = np.clip(np.searchsorted(pk[order], keys), 0, len(pk) - 1)
    hit = pk[order][pos] == keys
    res = order[pos]
    if not hit.all():
        miss = np.stack([(keys[~hit] >> 16) & 255, (keys[~hit] >> 8) & 255, keys[~hit] & 255], 1)
        res[~hit] = ((miss[:, None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    return res[inv.reshape(-1)]


def save_png(tex: Texture, path: str | Path, indexed: bool = False, palette: np.ndarray | None = None) -> None:
    """Save a texture. indexed=True writes a palettised PNG (palette = (K, 3) uint8, or the image's
    own colours); fully transparent texels get one extra transparent palette entry."""
    rgba = to_uint8(tex.data)
    if not indexed:
        Image.fromarray(rgba, "RGBA").save(path, format="PNG", optimize=True)
        return
    opaque = rgba[..., 3] >= 128
    if palette is None:
        palette = np.unique(rgba[opaque][:, :3], axis=0) if opaque.any() else np.zeros((1, 3), np.uint8)
    palette = np.asarray(palette, np.uint8)[:256]
    has_alpha = not opaque.all()
    if has_alpha and len(palette) >= 256:
        palette = palette[:255]
    idx = nearest_index(rgba[..., :3].reshape(-1, 3), palette).astype(np.uint8)
    pal = palette.reshape(-1).tolist()
    if has_alpha:
        clear = len(palette)
        idx[~opaque.reshape(-1)] = clear
        pal += [0, 0, 0]
    im = Image.fromarray(idx.reshape(rgba.shape[:2]), "P")
    im.putpalette(pal)
    if has_alpha:
        trns = bytes([255] * len(palette) + [0])
        im.save(path, format="PNG", transparency=trns, optimize=True)
    else:
        im.save(path, format="PNG", optimize=True)
