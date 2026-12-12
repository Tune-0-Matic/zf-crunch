"""Find texture files that a model refers to but that are not where the model says they are."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from .scene import Scene

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def candidate_dirs(model_dir: Path) -> list[Path]:
    """Folders searched, in priority order: model folder, textures subfolders, textures folders up to two
    levels up (packs often keep Exports/FBX next to Textures), other subfolders, siblings."""
    dirs = [model_dir, model_dir / "textures", model_dir / "Textures"]
    for up in (model_dir.parent, model_dir.parent.parent):
        dirs += [up / "textures", up / "Textures"]
    if model_dir.is_dir():
        dirs += sorted(p for p in model_dir.iterdir() if p.is_dir())
    parent = model_dir.parent
    if parent != model_dir and parent.is_dir():
        dirs += sorted(p for p in parent.iterdir() if p.is_dir() and p != model_dir)
    seen, out = set(), []
    for d in dirs:
        key = os.path.normcase(str(d.resolve())) if d.exists() else None
        if key and key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_texture(ref: str, model_dir: str | Path) -> str | None:
    """Resolve a texture reference: exact path, relative path, then a case-insensitive stem match
    (extension ignored) in the candidate folders. Returns an absolute path or None."""
    if not ref:
        return None
    model_dir = Path(model_dir)
    ref = ref.replace("\\", "/")
    direct = Path(ref) if Path(ref).is_absolute() else model_dir / ref
    if direct.is_file():
        return str(direct.resolve())
    stem = Path(ref.split("/")[-1]).stem.lower()
    for d in candidate_dirs(model_dir):
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS and f.stem.lower() == stem:
                log.info("texture %s resolved to %s", ref, f)
                return str(f.resolve())
    return None


def resolve_scene_textures(scene: Scene, model_dir: str | Path) -> list[tuple[int, str]]:
    """Fix every missing texture path in place. Returns (material index, slot) pairs still missing."""
    missing = []
    for mi, mat in enumerate(scene.materials):
        for slot, tex in mat.textures().items():
            if tex.data is not None or (tex.path and Path(tex.path).is_file()):
                continue
            found = find_texture(tex.path or tex.name, model_dir)
            if found:
                tex.path = found
            else:
                missing.append((mi, slot))
    return missing
