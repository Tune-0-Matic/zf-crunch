import struct

import numpy as np
import pytest
from PIL import Image

from core import dither
from core.batch import convert_many
from core.export import ExportOptions
from core.io_obj import write_obj
from core.palettes import BUILTIN, builtin, load_palette, save_gpl, to_array, to_hex
from core.settings import Settings
from tests import meshes

COLS = np.array([[255, 0, 0], [0, 128, 255], [18, 52, 86], [250, 250, 250]], np.uint8)


def _write_fixtures(d):
    """One file per supported format, all holding COLS."""
    files = {}
    save_gpl(d / "p.gpl", "Fixture", COLS)
    files["gpl"] = d / "p.gpl"
    (d / "jasc.pal").write_text("JASC-PAL\n0100\n4\n" + "\n".join(" ".join(map(str, c)) for c in COLS.tolist()) + "\n")
    files["jasc"] = d / "jasc.pal"
    data = b"".join(bytes(c) + b"\x00" for c in COLS.tolist())
    chunk = b"data" + struct.pack("<I", 4 + len(data)) + struct.pack("<HH", 0x300, 4) + data
    (d / "riff.pal").write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"PAL " + chunk)
    files["riff"] = d / "riff.pal"
    act = bytearray(768)
    act[:12] = COLS.tobytes()
    (d / "p.act").write_bytes(bytes(act) + struct.pack(">HH", 4, 0xFFFF))
    files["act"] = d / "p.act"
    (d / "p.hex").write_text("\n".join(h.lstrip("#") for h in to_hex(COLS)) + "\n")
    files["hex"] = d / "p.hex"
    (d / "paintnet.txt").write_text(";paint.net Palette File\n;Colors: 4\n" +
                                    "\n".join("FF" + h.lstrip("#").upper() for h in to_hex(COLS)) + "\n")
    files["paintnet"] = d / "paintnet.txt"
    img = np.zeros((8, 32, 3), np.uint8)
    for i, c in enumerate(COLS):
        img[:, i * 8:(i + 1) * 8] = c
    Image.fromarray(img).save(d / "swatch.png")
    files["image"] = d / "swatch.png"
    return files


@pytest.mark.parametrize("fmt", ["gpl", "jasc", "riff", "act", "hex", "paintnet", "image"])
def test_every_palette_format_parses_its_fixture(tmp_path, fmt):
    path = _write_fixtures(tmp_path)[fmt]
    name, cols = load_palette(path)
    assert np.array_equal(cols, COLS), fmt
    if fmt == "gpl":
        assert name == "Fixture"


def test_bad_palette_file_raises(tmp_path):
    (tmp_path / "x.hex").write_text("nothing useful\n")
    with pytest.raises(ValueError):
        load_palette(tmp_path / "x.hex")


def test_builtins_are_valid():
    assert len(BUILTIN) >= 12
    for name in BUILTIN:
        cols = builtin(name)
        assert 2 <= len(cols) <= 256
        assert len(np.unique(cols, axis=0)) == len(cols), name


def test_gpl_round_trip(tmp_path):
    save_gpl(tmp_path / "a.gpl", "Round", builtin("Commodore 64"))
    name, cols = load_palette(tmp_path / "a.gpl")
    assert name == "Round" and np.array_equal(cols, builtin("Commodore 64"))
    assert to_hex(to_array(to_hex(cols))) == to_hex(cols)


def _gradient(n=48):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    return np.stack([x, y, 0.5 * np.ones_like(x)], -1)


def test_there_are_17_patterns():
    assert len(dither.PATTERNS) == 17
    assert set(dither.LABELS) == set(dither.PATTERNS)


@pytest.mark.parametrize("pattern", dither.PATTERNS)
def test_each_pattern_is_valid_and_deterministic(pattern):
    img = _gradient()
    mask = np.ones(img.shape[:2], bool)
    pal = builtin("ZF Dusk 16") / 255.0
    a = dither.apply(img, mask, pal, pattern, 0.8)
    b = dither.apply(img, mask, pal, pattern, 0.8)
    assert a.shape == img.shape[:2] and a.min() >= 0 and a.max() < len(pal)
    assert np.array_equal(a, b)
    if pattern != "none":
        assert not np.array_equal(a, dither.apply(img, mask, pal, "none", 0.0))


def test_strength_zero_equals_no_dither():
    img = _gradient()
    mask = np.ones(img.shape[:2], bool)
    pal = builtin("Grey 4") / 255.0
    assert np.array_equal(dither.apply(img, mask, pal, "floyd_steinberg", 0.0), dither.apply(img, mask, pal, "none", 1.0))


def test_one_palette_across_many_assets(tmp_path):
    """Batch convert with a fixed palette: every texture uses only that palette's colours."""
    for n, make in (("a", meshes.cube), ("b", meshes.torus)):
        write_obj(make(), tmp_path / f"{n}.obj")
    pal = builtin("Game Boy Green")
    st = Settings(tex_size=32, palette=to_hex(pal), palette_name="Game Boy Green", dither_pattern="bayer4")
    items = convert_many(sorted(tmp_path.glob("*.obj")), st, ExportOptions(format="gltf", texture="rgba"),
                         tmp_path / "out")
    assert all(i.ok for i in items)
    allowed = {tuple(c) for c in pal.tolist()}
    for png in (tmp_path / "out").glob("*.png"):
        px = np.asarray(Image.open(png).convert("RGBA"))
        used = {tuple(c) for c in px[px[..., 3] > 0][:, :3].tolist()}
        assert used <= allowed, png.name
