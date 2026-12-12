"""Palette files (GPL, JASC/RIFF PAL, ACT, HEX, paint.net TXT, swatch images) and built-in palettes.

Built-ins are either hardware colour sets (factual colour values) or original to ZF Crunch."""
from __future__ import annotations

import itertools
import struct
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".png", ".bmp", ".gif", ".jpg", ".jpeg", ".tga", ".webp"}


def _hexes(s: str) -> list[str]:
    return [h for h in s.split()]


BUILTIN: dict[str, list[str]] = {
    "Game Boy Green": _hexes("0f380f 306230 8bac0f 9bbc0f"),
    "Grey 4": _hexes("000000 555555 aaaaaa ffffff"),
    "CGA Mode 4 High": _hexes("000000 55ffff ff55ff ffffff"),
    "CGA / EGA 16": _hexes("000000 0000aa 00aa00 00aaaa aa0000 aa00aa aa5500 aaaaaa "
                           "555555 5555ff 55ff55 55ffff ff5555 ff55ff ffff55 ffffff"),
    "Commodore 64": _hexes("000000 ffffff 68372b 70a4b2 6f3d86 588d43 352879 b8c76f "
                           "6f4f25 433900 9a6759 444444 6c6c6c 9ad284 6c5eb5 959595"),
    "ZX Spectrum": _hexes("000000 0000d7 d70000 d700d7 00d700 00d7d7 d7d700 d7d7d7 "
                          "0000ff ff0000 ff00ff 00ff00 00ffff ffff00 ffffff"),
    "Apple II Lo-Res": _hexes("000000 722640 40337f e434fe 0e5940 808080 1b9afe bfb3ff "
                              "404c00 e46501 f1a6bf 1bcb01 bfcc80 8dd9bf ffffff"),
    "MSX": _hexes("000000 3eb849 74d07d 5955e0 8076f1 b95e51 65dbef db6559 "
                  "ff897d ccc35e ded087 3aa241 b766b5 cccccc ffffff"),
    "VGA 16": _hexes("000000 800000 008000 808000 000080 800080 008080 c0c0c0 "
                     "808080 ff0000 00ff00 ffff00 0000ff ff00ff 00ffff ffffff"),
    "Teletext 8": _hexes("000000 ff0000 00ff00 ffff00 0000ff ff00ff 00ffff ffffff"),
    "Amstrad CPC 27": ["%02x%02x%02x" % c for c in itertools.product((0, 0x80, 0xFF), repeat=3)],
    "Web Safe 216": ["%02x%02x%02x" % c for c in itertools.product(range(0, 256, 51), repeat=3)],
    "RGB 3-3-2": ["%02x%02x%02x" % (r * 255 // 7, g * 255 // 7, b * 255 // 3)
                  for r in range(8) for g in range(8) for b in range(4)],
    "Greyscale 16": ["%02x%02x%02x" % (v, v, v) for v in range(0, 256, 17)],
    "ZF Dusk 16": _hexes("0d0b14 1f1830 3a2747 5c3359 8a4060 b8565c d9805a eab676 "
                         "f2e2a8 8fc7a0 4f9a8f 2f6b73 23465c 1c2a3d 6b6f80 c4c1cc"),
    "ZF Moss 8": _hexes("141a12 2c3a24 4d5e34 7f8a4a b3b06a d9d2a0 8a5a3a 4a2e22"),
}


def to_array(hexes: list[str]) -> np.ndarray:
    """['#rrggbb' or 'rrggbb'] -> (K, 3) uint8."""
    return np.array([[int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes], np.uint8).reshape(-1, 3)


def to_hex(colors: np.ndarray) -> list[str]:
    return ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in np.asarray(colors).reshape(-1, 3)]


def builtin(name: str) -> np.ndarray:
    for k, v in BUILTIN.items():
        if k.lower() == name.lower():
            return to_array(v)
    raise ValueError(f"unknown built-in palette '{name}'")


def _gpl(text: str) -> tuple[str, list]:
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("GIMP Palette"):
        raise ValueError("not a GIMP palette")
    name, cols = "", []
    for line in lines[1:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("name:"):
            name = s.split(":", 1)[1].strip()
            continue
        if s.lower().startswith("columns:"):
            continue
        parts = s.split()
        if len(parts) >= 3 and all(p.lstrip("-").isdigit() for p in parts[:3]):
            cols.append([int(p) for p in parts[:3]])
    return name, cols


def _jasc(text: str) -> list:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 3 or lines[0] != "JASC-PAL":
        raise ValueError("not a JASC palette")
    n = int(lines[2])
    return [[int(v) for v in l.split()[:3]] for l in lines[3:3 + n]]


def _riff(data: bytes) -> list:
    if data[:4] != b"RIFF" or data[8:12] != b"PAL ":
        raise ValueError("not a RIFF palette")
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cid == b"data":
            _, count = struct.unpack("<HH", data[pos + 8:pos + 12])
            raw = data[pos + 12:pos + 12 + 4 * count]
            return [list(raw[i:i + 3]) for i in range(0, len(raw), 4)]
        pos += 8 + size + (size & 1)
    raise ValueError("RIFF palette has no data chunk")


def _act(data: bytes) -> list:
    if len(data) < 768:
        raise ValueError("ACT palette must be at least 768 bytes")
    count = 256
    if len(data) >= 772:
        count = struct.unpack(">H", data[768:770])[0] or 256
    return [list(data[i * 3:i * 3 + 3]) for i in range(min(count, 256))]


def _hexfile(text: str) -> list:
    out = []
    for line in text.splitlines():
        s = line.strip().lstrip("#")
        if len(s) >= 6 and all(c in "0123456789abcdefABCDEF" for c in s[:6]):
            out.append([int(s[i:i + 2], 16) for i in (0, 2, 4)])
    return out


def _paintnet(text: str) -> list:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if len(s) == 8 and all(c in "0123456789abcdefABCDEF" for c in s):
            out.append([int(s[i:i + 2], 16) for i in (2, 4, 6)])  # AARRGGBB
    return out


def _image(path: Path) -> list:
    from PIL import Image
    with Image.open(path) as im:
        px = np.asarray(im.convert("RGBA")).reshape(-1, 4)
    px = px[px[:, 3] > 0][:, :3]
    _, first = np.unique(px, axis=0, return_index=True)
    ordered = px[np.sort(first)]  # reading order of first appearance
    if len(ordered) > 256:
        raise ValueError(f"swatch image has {len(ordered)} colours (max 256)")
    return ordered.tolist()


def load_palette(path: str | Path) -> tuple[str, np.ndarray]:
    """Read any supported palette file. Returns (name, (K, 3) uint8). Raises ValueError."""
    path = Path(path)
    ext = path.suffix.lower()
    name = path.stem
    data = path.read_bytes()
    if ext in IMAGE_EXTS:
        cols = _image(path)
    elif ext == ".act":
        cols = _act(data)
    elif ext == ".pal":
        cols = _riff(data) if data[:4] == b"RIFF" else _jasc(data.decode("utf-8", "replace"))
    else:
        text = data.decode("utf-8", "replace")
        if text.lstrip().startswith("GIMP Palette"):
            gname, cols = _gpl(text)
            name = gname or name
        elif text.lstrip().startswith("JASC-PAL"):
            cols = _jasc(text)
        elif ext == ".txt" or any(l.strip().startswith(";") for l in text.splitlines()[:3]):
            cols = _paintnet(text)
        else:
            cols = _hexfile(text)
    arr = np.clip(np.array(cols, np.int64).reshape(-1, 3), 0, 255).astype(np.uint8)
    if len(arr) == 0:
        raise ValueError(f"{path.name} contains no colours")
    return name, arr[:256]


def save_gpl(path: str | Path, name: str, colors: np.ndarray) -> None:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    lines += ["%3d %3d %3d\t#%02x%02x%02x" % (*c, *c) for c in np.asarray(colors, int).tolist()]
    Path(path).write_text("\n".join(lines) + "\n", "utf-8")


def save_hex(path: str | Path, colors: np.ndarray) -> None:
    Path(path).write_text("\n".join(h.lstrip("#") for h in to_hex(colors)) + "\n", "utf-8")

