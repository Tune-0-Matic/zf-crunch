"""Locate external programs used by the slow comparison tests."""
import os
import shutil
from pathlib import Path


def find_blender() -> Path | None:
    """ZFCRUNCH_BLENDER, then `blender` on PATH, then ~/Documents/Apps/Blender/*/blender.exe."""
    local = sorted((Path.home() / "Documents/Apps/Blender").glob("*/blender.exe"))
    cand = [os.environ.get("ZFCRUNCH_BLENDER"), shutil.which("blender"), *map(str, local)]
    return next((Path(c) for c in cand if c and Path(c).is_file()), None)
