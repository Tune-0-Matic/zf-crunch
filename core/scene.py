"""The single internal scene model shared by every importer, the pipeline and every exporter.

Conventions: Y-up, metres, right-handed, counter-clockwise front faces, quaternions are (x, y, z, w),
colours are float32 0..1 in sRGB encoding. Importers convert into this; exporters convert out of it.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import mathutil

log = logging.getLogger(__name__)


@dataclass
class Texture:
    """An image used by a material. Either a file path, decoded pixels, or both."""
    path: str | None = None
    data: np.ndarray | None = None  # (H, W, 4) float32 0..1
    name: str = ""

    def load(self) -> np.ndarray | None:
        """Decode the image on first use. Returns None when the file is missing or unreadable."""
        if self.data is None and self.path:
            try:
                from PIL import Image
                with Image.open(self.path) as im:
                    self.data = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
            except (OSError, ValueError) as exc:
                log.warning("cannot read texture %s: %s", self.path, exc)
                return None
        return self.data

    @property
    def missing(self) -> bool:
        return self.data is None and not (self.path and Path(self.path).is_file())


@dataclass
class Material:
    """PBR-ish material: factors plus optional texture maps."""
    name: str = "material"
    base_color: tuple = (1.0, 1.0, 1.0, 1.0)
    base_color_tex: Texture | None = None
    alpha_mode: str = "OPAQUE"  # OPAQUE | MASK | BLEND
    alpha_cutoff: float = 0.5
    opacity_tex: Texture | None = None  # separate opacity mask (R channel)
    normal_tex: Texture | None = None
    normal_scale: float = 1.0
    metallic: float = 0.0
    roughness: float = 1.0
    metallic_tex: Texture | None = None
    metallic_channel: int = 2  # glTF packs metalness in B
    emissive: tuple = (0.0, 0.0, 0.0)
    emissive_tex: Texture | None = None
    occlusion_tex: Texture | None = None
    occlusion_channel: int = 0
    double_sided: bool = False

    def textures(self) -> dict[str, Texture]:
        """All texture slots that are set, keyed by channel name."""
        names = ["base_color_tex", "opacity_tex", "normal_tex", "metallic_tex", "emissive_tex", "occlusion_tex"]
        return {n: getattr(self, n) for n in names if getattr(self, n) is not None}

    @property
    def transparent(self) -> bool:
        return self.alpha_mode != "OPAQUE" or self.opacity_tex is not None or self.base_color[3] < 1.0


@dataclass
class Mesh:
    """Indexed triangle mesh. All per-vertex arrays have len(positions) rows."""
    name: str
    positions: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M, 3) int32
    normals: np.ndarray | None = None  # (N, 3)
    uvs: list = field(default_factory=list)  # list of (N, 2) float32, glTF convention (v down)
    colors: np.ndarray | None = None  # (N, 4)
    face_materials: np.ndarray | None = None  # (M,) int32, index into Scene.materials
    joints: np.ndarray | None = None  # (N, 4) int32, index into Skin.joints
    weights: np.ndarray | None = None  # (N, 4) float32

    def __post_init__(self) -> None:
        self.positions = np.ascontiguousarray(self.positions, dtype=np.float32)
        self.indices = np.ascontiguousarray(self.indices, dtype=np.int32).reshape(-1, 3)
        if self.face_materials is None:
            self.face_materials = np.zeros(len(self.indices), np.int32)

    @property
    def triangle_count(self) -> int:
        return int(len(self.indices))

    def ensure_normals(self) -> np.ndarray:
        if self.normals is None:
            self.normals = mathutil.vertex_normals(self.positions, self.indices)
        return self.normals


@dataclass
class Node:
    """Transform hierarchy entry. parent is a node index or -1."""
    name: str
    parent: int = -1
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    mesh: int | None = None
    skin: int | None = None

    def local_matrix(self) -> np.ndarray:
        return mathutil.compose(self.translation, self.rotation, self.scale)


@dataclass
class Skin:
    """Skeleton binding: joints are node indices; inverse_bind is (J, 4, 4)."""
    joints: list
    inverse_bind: np.ndarray
    name: str = "skin"


@dataclass
class Channel:
    """Keyframes for one node property. path is translation | rotation | scale."""
    node: int
    path: str
    times: np.ndarray  # (K,) seconds
    values: np.ndarray  # (K, 3) or (K, 4)
    interpolation: str = "LINEAR"  # LINEAR | STEP


@dataclass
class AnimationClip:
    name: str
    channels: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max((float(c.times[-1]) for c in self.channels if len(c.times)), default=0.0)


@dataclass
class Scene:
    nodes: list = field(default_factory=list)
    meshes: list = field(default_factory=list)
    materials: list = field(default_factory=list)
    skins: list = field(default_factory=list)
    clips: list = field(default_factory=list)
    source_path: str = ""

    def copy(self) -> "Scene":
        return copy.deepcopy(self)

    def world_matrices(self) -> list[np.ndarray]:
        """World matrix of every node (parents may appear after children)."""
        out: list = [None] * len(self.nodes)

        def get(i: int) -> np.ndarray:
            if out[i] is None:
                n = self.nodes[i]
                local = n.local_matrix()
                out[i] = local if n.parent < 0 else get(n.parent) @ local
            return out[i]

        for i in range(len(self.nodes)):
            get(i)
        return out

    def mesh_nodes(self) -> list[int]:
        """Indices of nodes that carry a mesh: the 'pieces' shown in the UI."""
        return [i for i, n in enumerate(self.nodes) if n.mesh is not None]

    @property
    def triangle_count(self) -> int:
        return sum(self.meshes[self.nodes[i].mesh].triangle_count for i in self.mesh_nodes())

    @property
    def rigged(self) -> bool:
        return bool(self.skins) and any(self.nodes[i].skin is not None for i in self.mesh_nodes())

    def joint_count(self) -> int:
        return len({j for s in self.skins for j in s.joints})

    def summary(self) -> dict:
        """Counts used by round-trip tests and the UI status bar."""
        return {
            "triangles": self.triangle_count,
            "uv_sets": max((len(self.meshes[self.nodes[i].mesh].uvs) for i in self.mesh_nodes()), default=0),
            "materials": len(self.materials),
            "bones": self.joint_count(),
            "clips": len(self.clips),
        }
