"""Command-line converter: zfcrunch INPUT... --out DIR [options]. Exits non-zero if any file fails."""
from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path

from core import dither
from core.batch import convert_many
from core.export import PRESETS, ExportOptions, preset
from core.palettes import builtin, load_palette, to_hex
from core.project import Project
from core.settings import Settings

log = logging.getLogger("zfcrunch")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="zfcrunch", description="Convert 3D models into PS1-style game assets.")
    p.add_argument("inputs", nargs="*", help="model files or glob patterns (.obj .gltf .glb .fbx .blend); "
                                             "optional with --project, which names its own model")
    p.add_argument("--out", default="out", help="output folder (default: out)")
    p.add_argument("--project", help=".zfc project file to take settings from (flags override it)")
    g = p.add_argument_group("geometry")
    g.add_argument("--tris", type=int, help="target triangle count")
    g.add_argument("--keep-percent", type=float, help="target as a percentage of the source triangles")
    g.add_argument("--mode", choices=["whole", "pieces"], help="reduce the whole model or each piece separately")
    g.add_argument("--remove-hidden", action="store_true", default=None, help="delete faces never seen from outside")
    u = p.add_argument_group("uv / texture")
    u.add_argument("--tex", type=int, help="texture size in pixels (4-2048)")
    u.add_argument("--pixel-size", type=float, metavar="TEXELS_PER_UNIT", help="derive atlas size from texel density")
    u.add_argument("--uv-seed", type=int, help="UV packing seed")
    u.add_argument("--preserve-uvs", action="store_true", default=None, help="repack the original UV islands")
    b = p.add_argument_group("bake")
    b.add_argument("--occlusion", type=float, help="ambient occlusion strength 0-1")
    b.add_argument("--relief", type=float, help="normal-map relief strength 0-1")
    b.add_argument("--light", metavar="AZ,EL,STRENGTH", help="bake a directional light, e.g. 45,50,0.5")
    b.add_argument("--alpha-cutoff", type=float, help="alpha cut-out threshold 0-1")
    c = p.add_argument_group("colour")
    c.add_argument("--colors", type=int, help="palette size 2-256")
    c.add_argument("--quantizer", choices=["median_cut", "kmeans"])
    c.add_argument("--palette", help="palette file (.gpl .pal .act .hex .txt or image) or built-in name")
    c.add_argument("--rgb555", action="store_true", default=None, help="snap colours to PS1 15-bit")
    c.add_argument("--rgb555-raw", action="store_true", default=None,
                   help="with --rgb555: expand 5-bit as v<<3 (white = 248) instead of bit replication")
    c.add_argument("--dither", type=float, help="dither strength 0-1")
    c.add_argument("--dither-pattern", help="one of: " + ", ".join(dither.PATTERNS))
    c.add_argument("--brightness", type=float)
    c.add_argument("--contrast", type=float)
    c.add_argument("--saturation", type=float)
    e = p.add_argument_group("export")
    e.add_argument("--preset", help="engine preset: " + ", ".join(PRESETS) + " or a saved preset name")
    e.add_argument("--format", choices=["glb", "gltf", "obj", "fbx"])
    e.add_argument("--keep-separate", action="store_true", default=None, help="keep pieces as separate objects")
    e.add_argument("--pivot", choices=["original", "bounds_center", "bottom_center", "custom"])
    e.add_argument("--texture-format", choices=["indexed", "rgba"])
    e.add_argument("--no-weld", action="store_true", help="do not weld vertices on export")
    e.add_argument("--resample-fps", type=float, help="resample animation to N fps with held keys")
    e.add_argument("-v", "--verbose", action="store_true")
    return p


def expand_inputs(patterns: list[str], unmatched: list[str] | None = None) -> list[Path]:
    """Expand globs (Windows shells do not), keep order, drop duplicates. Patterns that match nothing
    are appended to `unmatched`."""
    unmatched = [] if unmatched is None else unmatched
    seen, out = set(), []
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True)) if any(ch in pat for ch in "*?[") else [pat]
        if not hits:
            log.error("no files match %s", pat)
            unmatched.append(pat)
        for h in hits:
            key = str(Path(h).resolve()).lower()
            if key not in seen:
                seen.add(key)
                out.append(Path(h))
    return out


def resolve_palette(arg: str) -> tuple[str, list]:
    path = Path(arg)
    if path.is_file():
        name, cols = load_palette(path)
    else:
        name, cols = arg, builtin(arg)
    return name, to_hex(cols)


RANGES = {"tris": (4, 500_000), "keep_percent": (0.1, 100.0), "tex": (4, 2048), "pixel_size": (1.0, 4096.0),
          "occlusion": (0.0, 1.0), "relief": (0.0, 1.0), "alpha_cutoff": (0.0, 1.0), "colors": (2, 256),
          "dither": (0.0, 1.0), "brightness": (-1.0, 1.0), "contrast": (-1.0, 1.0), "saturation": (-1.0, 1.0),
          "resample_fps": (0.0, 240.0)}  # same limits as the app's controls


def apply_args(a: argparse.Namespace, st: Settings, ex: ExportOptions) -> None:
    """Overlay explicit command-line flags onto project/default settings."""
    for arg, (lo, hi) in RANGES.items():
        v = getattr(a, arg)
        if v is not None and not lo <= v <= hi:
            raise ValueError(f"--{arg.replace('_', '-')} must be between {lo:g} and {hi:g} (got {v:g})")
    if a.tris is not None:
        st.target_mode, st.target_tris = "triangles", a.tris
    if a.keep_percent is not None:
        st.target_mode, st.keep_percent = "percent", a.keep_percent
    simple = {"mode": "reduce_mode", "remove_hidden": "remove_hidden", "tex": "tex_size", "uv_seed": "uv_seed",
              "occlusion": "occlusion", "relief": "relief", "alpha_cutoff": "alpha_cutoff", "colors": "colors",
              "quantizer": "quantizer", "rgb555": "rgb555", "rgb555_raw": "rgb555_raw", "dither": "dither_strength",
              "brightness": "brightness", "contrast": "contrast", "saturation": "saturation"}
    for arg, attr in simple.items():
        if getattr(a, arg) is not None:
            setattr(st, attr, getattr(a, arg))
    if a.pixel_size is not None:
        st.pixel_size_mode, st.texels_per_unit = True, a.pixel_size
    if a.preserve_uvs:
        st.uv_mode = "preserve"
    if a.dither_pattern is not None:
        st.dither_pattern = dither.canonical(a.dither_pattern)
    elif a.dither is not None and st.dither_pattern == "none" and a.dither > 0:
        st.dither_pattern = "bayer4"
    if a.light:
        try:
            az, el, strength = (float(x) for x in a.light.split(","))
        except ValueError:
            raise ValueError(f"--light needs three numbers AZ,EL,STRENGTH, e.g. 45,50,0.5 (got {a.light!r})") from None
        st.light_enabled, st.light_azimuth, st.light_elevation, st.light_strength = True, az, el, strength
    if a.palette:
        st.palette_name, st.palette = resolve_palette(a.palette)
    for arg, attr in {"format": "format", "keep_separate": "keep_separate", "pivot": "pivot",
                      "texture_format": "texture", "resample_fps": "resample_fps"}.items():
        if getattr(a, arg) is not None:
            setattr(ex, attr, getattr(a, arg))
    if a.no_weld:
        ex.weld = False


def run(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may not encode every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = build_parser()
    a = parser.parse_args(argv)
    if not a.inputs and not a.project:
        parser.error("give one or more model files, or --project")  # exits with code 2
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        project = Project.load(a.project) if a.project else Project()
        st, ex = project.settings, project.export
        if a.preset:
            ex = preset(a.preset)
        apply_args(a, st, ex)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    unmatched: list[str] = []
    inputs = expand_inputs(a.inputs, unmatched)
    if not inputs and project.source:
        inputs = [Path(project.source)]
    if not inputs:
        print("error: no input files", file=sys.stderr)
        return 1
    def report(_i: int, _n: int, item) -> None:
        if item.ok:
            st_ = item.stats
            print(f"{item.source.name}: {st_['source_triangles']} -> {st_['triangles']} tris, "
                  f"{st_['atlas_width']}x{st_['atlas_height']} px, {st_['colors']} colours, "
                  f"{st_['times']['total']:.2f}s -> {item.output}")
            for w in item.warnings:
                print(f"  warning: {w}")
        else:
            print(f"{item.source.name}: FAILED: {item.message}", file=sys.stderr)

    items = convert_many(inputs, st, ex, Path(a.out), progress=report)
    failures = sum(not i.ok for i in items) + len(unmatched)  # a pattern that matched nothing was not converted
    return 1 if failures else 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
