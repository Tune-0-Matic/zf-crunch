"""17 dither patterns: ordered/threshold patterns are vectorised, error diffusion runs per pixel."""
from __future__ import annotations

import numpy as np

from .colour import PaletteLUT

ORDERED = ["bayer2", "bayer4", "bayer8", "blue_noise", "white_noise", "halftone", "lines", "crosshatch"]
DIFFUSION = {
    # name: (taps as (dx, dy, weight), divisor)
    "floyd_steinberg": ([(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)], 16),
    "atkinson": ([(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 8),
    "jarvis_judice_ninke": ([(1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
                             (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)], 48),
    "stucki": ([(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)], 42),
    "burkes": ([(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2)], 32),
    "sierra": ([(1, 0, 5), (2, 0, 3), (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
                (-1, 2, 2), (0, 2, 3), (1, 2, 2)], 32),
    "two_row_sierra": ([(1, 0, 4), (2, 0, 3), (-2, 1, 1), (-1, 1, 2), (0, 1, 3), (1, 1, 2), (2, 1, 1)], 16),
    "sierra_lite": ([(1, 0, 2), (-1, 1, 1), (0, 1, 1)], 4),
}
PATTERNS = ["none"] + ORDERED[:3] + ["floyd_steinberg", "atkinson", "jarvis_judice_ninke", "stucki", "burkes",
                                     "sierra", "two_row_sierra", "sierra_lite"] + ORDERED[3:]
LABELS = {
    "none": "None", "bayer2": "Bayer 2×2", "bayer4": "Bayer 4×4", "bayer8": "Bayer 8×8",
    "floyd_steinberg": "Floyd–Steinberg", "atkinson": "Atkinson", "jarvis_judice_ninke": "Jarvis–Judice–Ninke",
    "stucki": "Stucki", "burkes": "Burkes", "sierra": "Sierra", "two_row_sierra": "Two-Row Sierra",
    "sierra_lite": "Sierra Lite", "blue_noise": "Blue noise", "white_noise": "White noise",
    "halftone": "Halftone dots", "lines": "Horizontal lines", "crosshatch": "Crosshatch",
}
ALIASES = {"bayer": "bayer4", "fs": "floyd_steinberg", "jjn": "jarvis_judice_ninke", "blue": "blue_noise",
           "noise": "white_noise", "white": "white_noise", "horizontal_lines": "lines"}


def canonical(name: str) -> str:
    n = (name or "none").strip().lower().replace("-", "_").replace(" ", "_")
    n = ALIASES.get(n, n)
    if n not in PATTERNS:
        raise ValueError(f"unknown dither pattern '{name}'; choose from: {', '.join(PATTERNS)}")
    return n


def bayer(n: int) -> np.ndarray:
    """n x n Bayer matrix normalised to [0, 1)."""
    m = np.array([[0]])
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


_BLUE: np.ndarray | None = None


def blue_noise(size: int = 64) -> np.ndarray:
    """High-pass filtered white noise, rank-equalised to [0, 1): a cheap deterministic blue-noise tile."""
    global _BLUE
    if _BLUE is None or _BLUE.shape[0] != size:
        rng = np.random.default_rng(1234)
        w = rng.random((size, size))
        f = np.fft.fftfreq(size)
        r = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
        for _ in range(4):  # repeatedly suppress low frequencies, then re-equalise
            w = np.real(np.fft.ifft2(np.fft.fft2(w) * (1 - np.exp(-(r / 0.18) ** 2))))
            w = (np.argsort(np.argsort(w.ravel())).reshape(size, size) + 0.5) / w.size
        _BLUE = w
    return _BLUE


def threshold_map(pattern: str, h: int, w: int) -> np.ndarray:
    """Per-pixel threshold in [0, 1) for an ordered pattern."""
    y, x = np.mgrid[0:h, 0:w]
    if pattern in ("bayer2", "bayer4", "bayer8"):
        n = int(pattern[-1])
        return bayer(n)[y % n, x % n]
    if pattern == "blue_noise":
        b = blue_noise()
        return b[y % b.shape[0], x % b.shape[1]]
    if pattern == "white_noise":
        return np.random.default_rng(99).random((h, w))
    if pattern == "halftone":  # clustered-dot screen: dots grow from the cell centre
        m = np.array([[12, 5, 6, 13], [4, 0, 1, 7], [11, 3, 2, 8], [15, 10, 9, 14]])
        return (m[y % 4, x % 4] + 0.5) / 16.0
    if pattern == "lines":
        return np.array([0.125, 0.625, 0.375, 0.875])[y % 4]
    if pattern == "crosshatch":  # "\\" lines darken first, then "//" lines, then the gaps
        a = (x + y) % 4 == 0
        b = (x - y) % 4 == 0
        return np.where(a & b, 0.125, np.where(a, 0.375, np.where(b, 0.625, 0.875)))
    raise ValueError(pattern)


def palette_spread(palette: np.ndarray) -> float:
    """Typical distance between neighbouring palette colours: the dither amplitude for strength 1."""
    if len(palette) < 2:
        return 0.0
    d = np.sqrt(((palette[:, None] - palette[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def apply(rgb: np.ndarray, mask: np.ndarray, palette: np.ndarray, pattern: str, strength: float) -> np.ndarray:
    """Map an (H, W, 3) image onto the palette with the given dither. Returns (H, W) palette indices.
    Pixels outside mask are mapped without dithering (they are gutter or transparent)."""
    pattern = canonical(pattern)
    lut = PaletteLUT(palette)
    h, w = rgb.shape[:2]
    if pattern == "none" or strength <= 0 or len(palette) < 2:
        return lut.index(rgb)
    if pattern in DIFFUSION:
        return _diffuse(rgb, mask, lut, pattern, strength)
    amp = palette_spread(palette) * strength
    t = threshold_map(pattern, h, w)
    shifted = np.where(mask[..., None], rgb + (t[..., None] - 0.5) * amp, rgb)
    return lut.index(np.clip(shifted, 0, 1))


def _diffuse(rgb: np.ndarray, mask: np.ndarray, lut: PaletteLUT, pattern: str, strength: float) -> np.ndarray:
    """Serpentine error diffusion. Pure Python per pixel: fine up to 512 px, slow (seconds) at 2048."""
    taps, div = DIFFUSION[pattern]
    h, w = mask.shape
    buf = rgb.astype(np.float64).reshape(-1, 3).tolist()
    msk = mask.ravel().tolist()
    pal = lut.palette.tolist()
    table = lut.table.tolist()
    n = (1 << lut.BITS) - 1
    sh = lut.BITS
    out = [0] * (h * w)
    scaled = [(dx, dy, wt * strength / div) for dx, dy, wt in taps]
    for y in range(h):
        rev = y % 2 == 1
        xs = range(w - 1, -1, -1) if rev else range(w)
        for x in xs:
            i = y * w + x
            r, g, b = buf[i]
            qr = 0 if r < 0 else n if r > 1 else int(r * n + 0.5)
            qg = 0 if g < 0 else n if g > 1 else int(g * n + 0.5)
            qb = 0 if b < 0 else n if b > 1 else int(b * n + 0.5)
            k = table[(qr << (2 * sh)) | (qg << sh) | qb]
            out[i] = k
            if not msk[i]:
                continue
            pr, pg, pb = pal[k]
            er, eg, eb = r - pr, g - pg, b - pb
            for dx, dy, f in scaled:
                xx = x - dx if rev else x + dx
                yy = y + dy
                if 0 <= xx < w and yy < h:
                    j = yy * w + xx
                    if msk[j]:
                        c = buf[j]
                        c[0] += er * f
                        c[1] += eg * f
                        c[2] += eb * f
    return np.array(out, np.int64).reshape(h, w)
