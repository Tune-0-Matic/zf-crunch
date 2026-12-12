"""Load any supported model file into the internal scene, dispatching on the extension."""
from __future__ import annotations

from pathlib import Path

from .scene import Scene

EXTENSIONS = (".obj", ".gltf", ".glb", ".fbx", ".blend")


def load_model(path: str | Path) -> Scene:
    """Read a model. Raises ValueError for unsupported or unreadable files."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    ext = path.suffix.lower()
    try:
        if ext == ".obj":
            from .io_obj import read_obj
            scene = read_obj(path)
        elif ext in (".gltf", ".glb"):
            from .io_gltf import read_gltf
            scene = read_gltf(path)
        elif ext == ".fbx":
            from .io_fbx import read_fbx
            scene = read_fbx(path)
        elif ext == ".blend":
            from .io_blend import read_blend
            scene = read_blend(path)
        else:
            raise ValueError(f"unsupported file type '{ext}' (supported: {', '.join(EXTENSIONS)})")
    except ValueError:
        raise
    except Exception as exc:  # any parser failure is a bad input file, not a crash
        raise ValueError(f"cannot read {path.name}: {exc}") from exc
    if scene.triangle_count == 0:
        raise ValueError(f"{path.name} contains no triangles")
    return scene
