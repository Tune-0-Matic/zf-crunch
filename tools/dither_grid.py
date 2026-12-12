"""Render docs/dither_patterns.png: every dither pattern applied to the same gradient and palette."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import dither  # noqa: E402
from core.palettes import builtin  # noqa: E402

CELL, SCALE, COLS = 96, 2, 6


def sample() -> np.ndarray:
    """Horizontal luminance ramp on top, hue sweep below."""
    y, x = np.mgrid[0:CELL, 0:CELL] / (CELL - 1)
    ramp = np.repeat(x[..., None], 3, 2)
    hue = np.stack([0.5 + 0.5 * np.cos(2 * np.pi * (x + k / 3)) for k in range(3)], -1) * (0.3 + 0.7 * y[..., None])
    return np.where((y < 0.5)[..., None], ramp, hue)


def main(out: str = "docs/dither_patterns.png") -> None:
    pal = builtin("ZF Dusk 16") / 255.0
    img = sample()
    mask = np.ones(img.shape[:2], bool)
    rows = -(-len(dither.PATTERNS) // COLS)
    W, H = COLS * (CELL * SCALE + 8) + 8, rows * (CELL * SCALE + 26) + 8
    sheet = Image.new("RGB", (W, H), (28, 28, 30))
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(dither.PATTERNS):
        idx = dither.apply(img, mask, pal, name, 0.8)
        tile = Image.fromarray((pal[idx] * 255).astype(np.uint8)).resize((CELL * SCALE, CELL * SCALE), Image.NEAREST)
        x, y = 8 + (i % COLS) * (CELL * SCALE + 8), 8 + (i // COLS) * (CELL * SCALE + 26)
        sheet.paste(tile, (x, y))
        label = dither.LABELS[name].replace("\u00d7", "x").replace("\u2013", "-")  # PIL's default font is ASCII
        draw.text((x, y + CELL * SCALE + 4), label, fill=(255, 106, 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
