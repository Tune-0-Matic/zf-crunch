"""Export options, engine presets, axis/unit conversion, keep-separate + pivots, welding, key reduction."""
from __future__ import annotations

import copy
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import mathutil
from .scene import Channel, Mesh, Node, Scene
from .weld import weld_mesh

log = logging.getLogger(__name__)

Y_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # (x, y, z) -> (x, -z, y)


@dataclass
class ExportOptions:
    format: str = "glb"  # glb | gltf | obj | fbx
    up_axis: str = "y"  # y | z
    scale: float = 1.0  # metres -> file units (100 = centimetres)
    fbx_unit_cm: float = 100.0  # FBX UnitScaleFactor written to the file (cm per file unit)
    texture: str = "indexed"  # indexed | rgba
    filtering: str = "nearest"
    weld: bool = True
    keep_separate: bool = False
    pivot: str = "original"  # original | bounds_center | bottom_center | custom
    custom_pivot: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    piece_pivots: dict = field(default_factory=dict)  # node name -> pivot mode or [x, y, z]
    key_reduce: bool = False
    key_tolerance: float = 0.001
    resample_fps: float = 0.0  # > 0: resample animation with stepped keys (choppy PS1 look)
    unity_helper: bool = False
    godot_helper: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExportOptions":
        from .settings import typed_fields
        return cls(**typed_fields(cls, d))


PRESETS: dict[str, ExportOptions] = {
    "unity": ExportOptions(format="fbx", up_axis="y", scale=1.0, fbx_unit_cm=100.0, unity_helper=True),
    "unreal": ExportOptions(format="fbx", up_axis="z", scale=100.0, fbx_unit_cm=1.0),
    "godot": ExportOptions(format="glb", up_axis="y", scale=1.0, godot_helper=True),
    "blender": ExportOptions(format="glb", up_axis="y", scale=1.0),
    "blender_fbx": ExportOptions(format="fbx", up_axis="z", scale=1.0, fbx_unit_cm=100.0),
    "custom": ExportOptions(),
}
PRESET_LABELS = {"unity": "Unity (FBX, Y-up, m)", "unreal": "Unreal (FBX, Z-up, cm)", "godot": "Godot (GLB, Y-up, m)",
                 "blender": "Blender (GLB)", "blender_fbx": "Blender (FBX, Z-up)", "custom": "Custom"}


def preset(name: str) -> ExportOptions:
    key = name.lower()
    if key in PRESETS:
        return copy.deepcopy(PRESETS[key])
    user = load_user_presets()
    if name in user:
        return user[name]
    raise ValueError(f"unknown preset '{name}'; built in: {', '.join(PRESETS)}")


# ------------------------------------------------------------------------------------- user presets

def write_text_atomic(path: str | Path, text: str) -> None:
    """Write via a temp file in the same folder + os.replace, so a crash or full disk never leaves a
    half-written file (the old one stays intact)."""
    import os
    import tempfile
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def config_dir() -> Path:
    """Per-user config folder (created on demand)."""
    import os
    import sys
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    d = Path(os.environ.get("ZFCRUNCH_CONFIG_DIR", base / "ZF Crunch"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_user_presets() -> dict[str, ExportOptions]:
    try:
        p = config_dir() / "export_presets.json"
        if not p.is_file():
            return {}
        return {k: ExportOptions.from_dict(v) for k, v in json.loads(p.read_text("utf-8")).items()}
    except (OSError, ValueError, TypeError, AttributeError) as exc:  # AttributeError: JSON is not an object
        log.warning("ignoring unreadable user presets: %s", exc)
        return {}


def save_user_preset(name: str, opts: ExportOptions) -> None:
    presets = {k: v.to_dict() for k, v in load_user_presets().items()}
    presets[name] = opts.to_dict()
    write_text_atomic(config_dir() / "export_presets.json", json.dumps(presets, indent=2))


def delete_user_preset(name: str) -> None:
    presets = {k: v.to_dict() for k, v in load_user_presets().items() if k != name}
    write_text_atomic(config_dir() / "export_presets.json", json.dumps(presets, indent=2))


# ------------------------------------------------------------------------------------- scene shaping

def _pivot_for(mode, world_pos: np.ndarray, node_world: np.ndarray, custom) -> np.ndarray:
    if isinstance(mode, (list, tuple)):
        return np.asarray(mode, float)
    if mode == "bounds_center":
        return (world_pos.min(0) + world_pos.max(0)) / 2
    if mode == "bottom_center":
        c = (world_pos.min(0) + world_pos.max(0)) / 2
        return np.array([c[0], world_pos[:, 1].min(), c[2]])
    if mode == "custom":
        return np.asarray(custom, float)
    return node_world[:3, 3].copy()


def _concat(meshes: list[Mesh], name: str) -> Mesh:
    off = np.cumsum([0] + [len(m.positions) for m in meshes[:-1]])
    nuv = min(len(m.uvs) for m in meshes)

    def opt(attr, width, fill):
        if all(getattr(m, attr) is None for m in meshes):
            return None
        return np.concatenate([getattr(m, attr) if getattr(m, attr) is not None
                               else np.tile(np.asarray(fill, np.float32), (len(m.positions), 1)) for m in meshes])

    return Mesh(name=name, positions=np.concatenate([m.positions for m in meshes]),
                indices=np.concatenate([m.indices + o for m, o in zip(meshes, off)]),
                normals=np.concatenate([m.ensure_normals() for m in meshes]),
                uvs=[np.concatenate([m.uvs[k] for m in meshes]) for k in range(nuv)],
                colors=opt("colors", 4, (1, 1, 1, 1)),
                face_materials=np.concatenate([m.face_materials for m in meshes]),
                joints=opt("joints", 4, (0, 0, 0, 0)), weights=opt("weights", 4, (1, 0, 0, 0)))


def _animated_nodes(scene: Scene) -> set:
    return {c.node for clip in scene.clips for c in clip.channels}


def _has_animated_ancestor(scene: Scene, i: int, animated: set) -> bool:
    p = scene.nodes[i].parent
    while p >= 0:
        if p in animated:
            return True
        p = scene.nodes[p].parent
    return False


def arrange(scene: Scene, opts: ExportOptions) -> tuple[Scene, list[str]]:
    """Apply keep-separate / merge and pivots. Static pieces move to the root with their pivot as the node
    translation and vertices local to it; skinned meshes stay in bind space; pieces riding on animated
    bones keep their hierarchy."""
    out = copy.deepcopy(scene)
    warnings: list[str] = []
    world = out.world_matrices()
    animated = _animated_nodes(out)
    static, skinned = [], {}
    for i in out.mesh_nodes():
        n = out.nodes[i]
        if n.skin is not None and out.meshes[n.mesh].joints is not None:
            skinned.setdefault(n.skin, []).append(i)
        elif _has_animated_ancestor(out, i, animated) or i in animated:
            continue  # rigid attachment: leave as is
        else:
            static.append(i)

    def world_mesh(i: int) -> Mesh:
        m = copy.deepcopy(out.meshes[out.nodes[i].mesh])
        w = world[i]
        m.positions = mathutil.transform_points(w, m.positions)
        m.normals = mathutil.transform_normals(w, m.ensure_normals())
        if np.linalg.det(w[:3, :3]) < 0:
            m.indices = m.indices[:, ::-1].copy()
        return m

    if opts.keep_separate:
        for i in static:
            n = out.nodes[i]
            m = world_mesh(i)
            mode = opts.piece_pivots.get(n.name, opts.pivot)
            pv = _pivot_for(mode, m.positions, world[i], opts.custom_pivot)
            m.positions = (m.positions - pv).astype(np.float32)
            out.meshes[n.mesh] = m
            n.parent, n.translation, n.rotation, n.scale = -1, pv, np.array([0, 0, 0, 1.0]), np.ones(3)
    else:
        if len(static) > 1 or (static and opts.pivot != "original"):
            merged = _concat([world_mesh(i) for i in static], "model")
            pv = _pivot_for(opts.pivot, merged.positions, np.eye(4), opts.custom_pivot)
            merged.positions = (merged.positions - pv).astype(np.float32)
            for i in static:
                out.nodes[i].mesh = None
            out.meshes.append(merged)
            out.nodes.append(Node(name=Path(scene.source_path).stem or "model", translation=pv, mesh=len(out.meshes) - 1))
        for nodes in skinned.values():
            if len(nodes) > 1:
                merged = _concat([out.meshes[out.nodes[i].mesh] for i in nodes], out.nodes[nodes[0]].name)
                for i in nodes[1:]:
                    out.nodes[i].mesh = None
                out.meshes[out.nodes[nodes[0]].mesh] = merged
    return _prune(out), warnings


def _prune(scene: Scene) -> Scene:
    """Drop empty leaf nodes left behind by merging (never joints or animated nodes) and unused meshes."""
    keep_nodes = {j for s in scene.skins for j in s.joints} | _animated_nodes(scene)
    changed = True
    alive = [True] * len(scene.nodes)
    while changed:
        changed = False
        for i, n in enumerate(scene.nodes):
            if not alive[i] or n.mesh is not None or i in keep_nodes:
                continue
            if not any(alive[c] and cn.parent == i for c, cn in enumerate(scene.nodes)):
                alive[i] = False
                changed = True
    remap = {old: new for new, old in enumerate(i for i in range(len(scene.nodes)) if alive[i])}
    nodes = []
    for i, n in enumerate(scene.nodes):
        if alive[i]:
            n.parent = remap.get(n.parent, -1)
            nodes.append(n)
    scene.nodes = nodes
    for s in scene.skins:
        s.joints = [remap[j] for j in s.joints]
    for clip in scene.clips:
        clip.channels = [c for c in clip.channels if c.node in remap]
        for c in clip.channels:
            c.node = remap[c.node]
    used = sorted({n.mesh for n in scene.nodes if n.mesh is not None})
    mremap = {old: new for new, old in enumerate(used)}
    scene.meshes = [scene.meshes[i] for i in used]
    for n in scene.nodes:
        if n.mesh is not None:
            n.mesh = mremap[n.mesh]
    return scene


def convert_axes(scene: Scene, up: str, scale: float) -> Scene:
    """Re-express the scene (internally Y-up metres) in another up axis / unit scale."""
    R = Y_TO_Z_UP if up == "z" else np.eye(3)
    if np.allclose(R, np.eye(3)) and scale == 1.0:
        return scene
    out = copy.deepcopy(scene)
    C = np.eye(4)
    C[:3, :3] = R * scale
    Ci = np.linalg.inv(C)
    for n in out.nodes:
        n.translation, n.rotation, n.scale = mathutil.decompose(C @ n.local_matrix() @ Ci)
    for m in out.meshes:
        m.positions = (m.positions @ R.T * scale).astype(np.float32)
        if m.normals is not None:
            m.normals = (m.normals @ R.T).astype(np.float32)
    for s in out.skins:
        s.inverse_bind = np.stack([C @ ib @ Ci for ib in s.inverse_bind])
    qR = mathutil.mat3_to_quat(R)
    for clip in out.clips:
        for c in clip.channels:
            v = np.asarray(c.values, float)
            if c.path == "translation":
                c.values = v @ R.T * scale
            elif c.path == "rotation":
                c.values = _quat_mul(_quat_mul(np.broadcast_to(qR, v.shape), v), np.broadcast_to(qR * [-1, -1, -1, 1], v.shape))
            elif c.path == "scale":
                c.values = v @ np.abs(R).T
    return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


# ------------------------------------------------------------------------------------- animation keys

def _interp(times: np.ndarray, values: np.ndarray, t: np.ndarray, rotation: bool) -> np.ndarray:
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    span = np.where(times[i + 1] > times[i], times[i + 1] - times[i], 1)
    f = np.clip((t - times[i]) / span, 0, 1)
    if rotation:
        return mathutil.quat_slerp(values[i], values[i + 1], f)
    return values[i] + (values[i + 1] - values[i]) * f[:, None]


def reduce_keys(ch: Channel, tolerance: float) -> Channel:
    """Drop keys that linear interpolation between the kept neighbours reproduces within tolerance.
    Greedy forward pass; first and last keys are always kept."""
    t, v = np.asarray(ch.times, float), np.asarray(ch.values, float)
    if len(t) <= 2 or ch.interpolation == "STEP":
        return ch
    keep = [0]
    anchor = 0
    for k in range(2, len(t)):
        seg_t = t[anchor + 1:k]
        approx = _interp(t[[anchor, k]], v[[anchor, k]], seg_t, ch.path == "rotation")
        err = np.abs(approx - v[anchor + 1:k]).max()
        if err > tolerance:
            keep.append(k - 1)
            anchor = k - 1
    keep.append(len(t) - 1)
    return Channel(ch.node, ch.path, t[keep], v[keep], ch.interpolation)


def resample(ch: Channel, fps: float) -> Channel:
    """Sample the channel at a fixed rate and hold each value (STEP): the choppy PS1 look."""
    t, v = np.asarray(ch.times, float), np.asarray(ch.values, float)
    if len(t) < 2:
        return Channel(ch.node, ch.path, t, v, "STEP")
    nt = np.arange(0, t[-1] + 1e-9, 1.0 / fps)
    if nt[-1] < t[-1] - 1e-9:
        nt = np.append(nt, t[-1])
    nv = v[np.clip(np.searchsorted(t, nt, side="right") - 1, 0, len(t) - 1)] if ch.interpolation == "STEP" \
        else _interp(t, v, np.clip(nt, t[0], t[-1]), ch.path == "rotation")
    return Channel(ch.node, ch.path, nt, nv, "STEP")


def process_animation(scene: Scene, opts: ExportOptions) -> None:
    for clip in scene.clips:
        if opts.resample_fps > 0:
            clip.channels = [resample(c, opts.resample_fps) for c in clip.channels]
        elif opts.key_reduce:
            clip.channels = [reduce_keys(c, opts.key_tolerance) for c in clip.channels]


# ------------------------------------------------------------------------------------- entry point

def prepare(scene: Scene, opts: ExportOptions) -> tuple[Scene, list[str]]:
    """Everything an exporter needs done before writing: arrange, weld, animation, axes/units."""
    out, warnings = arrange(scene, opts)
    if opts.weld:
        out.meshes = [weld_mesh(m) for m in out.meshes]
    process_animation(out, opts)
    up = opts.up_axis if opts.format == "fbx" or opts.format == "obj" else "y"  # glTF is always Y-up metres
    out = convert_axes(out, up, opts.scale if opts.format in ("fbx", "obj") else 1.0)
    return out, warnings


def export(scene: Scene, path: str | Path, opts: ExportOptions, palette: np.ndarray | None = None) -> list[str]:
    """Write `scene` to `path` in opts.format. palette ((K, 3) 0..1) enables indexed PNG output."""
    path = Path(path)
    out, warnings = prepare(scene, opts)
    pal8 = np.rint(np.asarray(palette) * 255).astype(np.uint8) if (palette is not None and opts.texture == "indexed") else None
    fmt = opts.format.lower()
    if fmt in ("glb", "gltf"):
        from .io_gltf import write_gltf
        warnings += write_gltf(out, path.with_suffix("." + fmt), filtering=opts.filtering, indexed_palette=pal8)
    elif fmt == "obj":
        from .io_obj import write_obj
        warnings += write_obj(out, path.with_suffix(".obj"), palette=pal8)
    elif fmt == "fbx":
        from .io_fbx import write_fbx
        warnings += write_fbx(out, path.with_suffix(".fbx"), up_axis=opts.up_axis, unit_cm=opts.fbx_unit_cm,
                              indexed_palette=pal8)
    else:
        raise ValueError(f"unknown export format '{opts.format}'")
    from .helpers import write_helpers
    write_helpers(path.parent, opts)
    for w in warnings:
        log.warning(w)
    return warnings
