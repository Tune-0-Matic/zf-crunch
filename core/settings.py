"""Every conversion setting in one JSON-serialisable dataclass (used by UI, CLI and .zfc projects)."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields

log = logging.getLogger(__name__)


def typed_fields(cls, d: dict) -> dict:
    """The keys of `d` that are fields of dataclass `cls` and whose values have the default's type
    (ints accepted for floats, lists for tuples). Anything else is logged and dropped, so a hand-edited
    or corrupt file falls back to defaults instead of crashing later in the pipeline."""
    if not isinstance(d, dict):
        return {}
    defaults = cls()
    out = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v, ref = d[f.name], getattr(defaults, f.name)
        if ref is None:
            ok = True
        elif isinstance(ref, bool):
            ok = isinstance(v, bool)
        elif isinstance(ref, float):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
            v = float(v) if ok else v
        elif isinstance(ref, int):
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif isinstance(ref, tuple):
            ok = isinstance(v, (list, tuple)) and len(v) == len(ref)
            v = tuple(v) if ok else v
        else:
            ok = isinstance(v, type(ref))
        if ok:
            out[f.name] = v
        else:
            log.warning("ignoring %s.%s = %r (expected %s)", cls.__name__, f.name, v, type(ref).__name__)
    return out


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
    rgb555_raw: bool = False  # expand 5-bit colour as c << 3 (0..248) instead of bit replication (0..255)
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
        s = cls(**typed_fields(cls, d))
        overrides = {}
        for k, v in (s.piece_overrides or {}).items():
            o = v if isinstance(v, PieceOverride) else PieceOverride(**typed_fields(PieceOverride, v))
            if not (o.tris is None or (isinstance(o.tris, int) and not isinstance(o.tris, bool))):
                o.tris = None
            overrides[str(k)] = o
        s.piece_overrides = overrides
        return s
