"""Working geometry the pipeline passes between stages: source pieces (world space) and reduced pieces."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SourcePiece:
    """One mesh node of the input, flattened to world space (skinned meshes stay in bind space)."""
    node: int
    name: str
    positions: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None
    colors: np.ndarray | None
    face_mats: np.ndarray
    joints: np.ndarray | None = None
    weights: np.ndarray | None = None
    skin: int | None = None

    @property
    def diag(self) -> float:
        return float(np.linalg.norm(np.ptp(self.positions, axis=0))) if len(self.positions) else 0.0


@dataclass
class LowPiece:
    """A reduced piece after atlasing: per-vertex atlas UVs and the source vertex it came from."""
    positions: np.ndarray  # (W, 3)
    faces: np.ndarray  # (F, 3)
    normals: np.ndarray  # (W, 3) smooth, for bake ray directions
    uvs: np.ndarray  # (W, 2) atlas
    src_vertex: np.ndarray  # (W,) index into the SourcePiece arrays
    weld_id: np.ndarray  # (W,) vertices sharing a position share an id
