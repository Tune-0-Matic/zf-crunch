"""Every conversion setting in one JSON-serialisable dataclass (used by UI, CLI and .zfc projects)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


@dataclass
class PieceOverride:
    """Per-piece settings set from the pieces panel (right-click)."""
    tris: int | None = None  # fixed triangle target in Pieces mode
    importance: float = 1.0  # texel density multiplier, 0.25..4


@dataclass
class Settings:
    # geometry
    target_mode: str = "triangles"  # triangles | percent
    target_tris: int = 1000
    keep_percent: float = 25.0
    reduce_mode: str = "whole"  # whole | pieces
    remove_hidden: bool = False
    deleted_pieces: list = field(default_factory=list)  # node indices
    merge_groups: list = field(default_factory=list)  # lists of node indices merged into the first
    piece_overrides: dict = field(default_factory=dict)  # str(node index) -> PieceOverride
    # uv
    uv_mode: str = "atlas"  # atlas | preserve
    uv_seed: int = 0
    tex_size: int = 128
    pixel_size_mode: bool = False
    texels_per_unit: float = 64.0
    padding: int = 1
    # bake
    supersample: int = 0  # 0 = automatic
    occlusion: float = 0.0
    ao_rays: int = 24
    relief: float = 0.0
    metal_darken: float = 0.5
    emission: float = 1.0
    light_enabled: bool = False
    light_azimuth: float = 45.0
    light_elevation: float = 50.0
    light_strength: float = 0.5
    alpha_cutoff: float = 0.5
    # colour
    brightness: float = 0.0  # -1..1
    contrast: float = 0.0  # -1..1
    saturation: float = 0.0  # -1..1
    colors: int = 16
    quantizer: str = "median_cut"  # median_cut | kmeans
    rgb555: bool = False
    palette: list | None = None  # fixed palette as "#rrggbb" strings; None = generate
    palette_name: str = ""
    dither_pattern: str = "none"
    dither_strength: float = 0.5
    filtering: str = "nearest"  # nearest | linear (preview + export hint)

    def override(self, node: int) -> PieceOverride:
        o = self.piece_overrides.get(str(node))
        if isinstance(o, dict):
            o = PieceOverride(**o)
            self.piece_overrides[str(node)] = o
        return o or PieceOverride()

    def set_override(self, node: int, **kw) -> None:
        o = self.override(node)
        for k, v in kw.items():
            setattr(o, k, v)
        self.piece_overrides[str(node)] = o

    def to_dict(self) -> dict:
        d = asdict(self)
        d["piece_overrides"] = {k: (asdict(v) if isinstance(v, PieceOverride) else v)
                                for k, v in self.piece_overrides.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        """Build from a dict, ignoring unknown keys (older/newer project files)."""
        names = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in d.items() if k in names})
        s.piece_overrides = {str(k): PieceOverride(**v) if isinstance(v, dict) else v
                             for k, v in (s.piece_overrides or {}).items()}
        return s
