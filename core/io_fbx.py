"""FBX 7.x reader (binary + ASCII) and binary FBX 7.4 writer: meshes, materials, textures, skins, animation.

Reader output follows the scene conventions (Y-up, metres): the file's axis system and unit scale are
folded into one conjugation C, so world' = C·W·C⁻¹ and every mesh vertex v' = C·v."""
from __future__ import annotations

import io
import logging
import math
from pathlib import Path

import numpy as np

from . import mathutil
from .fbx_nodes import FILE_ID, TIME_ID, FNode, i64, parse, write_binary
from .scene import AnimationClip, Channel, Material, Mesh, Node, Scene, Skin, Texture
from .textures import find_texture

log = logging.getLogger(__name__)

TICKS = 46186158000  # FBX time units per second
ORDERS = ["XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX", "XYZ"]
LCL = {"Lcl Translation": "translation", "Lcl Rotation": "rotation", "Lcl Scaling": "scale"}
TEX_SLOTS = {"DiffuseColor": "base_color_tex", "Maya|baseColor": "base_color_tex", "base_color_map": "base_color_tex",
             "NormalMap": "normal_tex", "Bump": "normal_tex", "Maya|normalCamera": "normal_tex",
             "TransparentColor": "opacity_tex", "TransparencyFactor": "opacity_tex", "Opacity": "opacity_tex",
             "EmissiveColor": "emissive_tex", "EmissiveFactor": "emissive_tex", "Maya|emissionColor": "emissive_tex",
             "ReflectionFactor": "metallic_tex", "Maya|metalness": "metallic_tex", "Metallic": "metallic_tex"}


# ------------------------------------------------------------------------------------------- reading

def _props(node: FNode | None, defaults: dict | None = None) -> dict:
    """Properties70 as {name: [values]} layered over template defaults."""
    out = dict(defaults or {})
    p70 = node.find("Properties70") if node is not None else None
    for p in (p70.children if p70 is not None else []):
        if p.props:
            out[p.props[0]] = p.props[4:]
    return out


def _vec(p: dict, name: str, default) -> np.ndarray:
    v = p.get(name)
    return np.array([float(x) for x in v[:3]], float) if v and len(v) >= 3 else np.array(default, float)


def _num(p: dict, name: str, default: float) -> float:
    v = p.get(name)
    return float(v[0]) if v else default


def _euler(deg: np.ndarray, order: str = "XYZ") -> np.ndarray:
    """Euler degrees -> 4x4; order 'XYZ' means rotate about X first (M = Rz·Ry·Rx)."""
    m = np.eye(4)
    for axis in order:
        a = math.radians(deg["XYZ".index(axis)])
        c, s = math.cos(a), math.sin(a)
        r = np.eye(4)
        i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        m = r @ m
    return m


def _tr(v) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = v
    return m


def _sc(v) -> np.ndarray:
    return np.diag([*v, 1.0])


def local_matrix(p: dict, t=None, r=None, s=None) -> np.ndarray:
    """FBX node transform: T·Roff·Rp·Rpre·R·Rpost⁻¹·Rp⁻¹·Soff·Sp·S·Sp⁻¹ (pre/post only when RotationActive)."""
    t = _vec(p, "Lcl Translation", (0, 0, 0)) if t is None else t
    r = _vec(p, "Lcl Rotation", (0, 0, 0)) if r is None else r
    s = _vec(p, "Lcl Scaling", (1, 1, 1)) if s is None else s
    order = ORDERS[int(_num(p, "RotationOrder", 0)) % 7]
    active = bool(_num(p, "RotationActive", 0))
    pre = _euler(_vec(p, "PreRotation", (0, 0, 0))) if active else np.eye(4)
    post = _euler(_vec(p, "PostRotation", (0, 0, 0))) if active else np.eye(4)
    rp, sp = _vec(p, "RotationPivot", (0, 0, 0)), _vec(p, "ScalingPivot", (0, 0, 0))
    return (_tr(t) @ _tr(_vec(p, "RotationOffset", (0, 0, 0))) @ _tr(rp) @ pre @ _euler(r, order)
            @ np.linalg.inv(post) @ _tr(-rp) @ _tr(_vec(p, "ScalingOffset", (0, 0, 0))) @ _tr(sp) @ _sc(s) @ _tr(-sp))


def _geometric(p: dict) -> np.ndarray:
    return (_tr(_vec(p, "GeometricTranslation", (0, 0, 0))) @ _euler(_vec(p, "GeometricRotation", (0, 0, 0)))
            @ _sc(_vec(p, "GeometricScaling", (1, 1, 1))))


def _axis_matrix(gs: dict) -> np.ndarray:
    """4x4 C taking file coordinates to Y-up, right-handed, metres."""
    rows = []
    for axis, sign, default in (("CoordAxis", "CoordAxisSign", 0), ("UpAxis", "UpAxisSign", 1),
                                ("FrontAxis", "FrontAxisSign", 2)):
        e = np.zeros(3)
        e[int(_num(gs, axis, default))] = _num(gs, sign, 1)
        rows.append(e)
    c = np.eye(4)
    c[:3, :3] = np.array(rows) * _num(gs, "UnitScaleFactor", 1.0) / 100.0
    return c


class _Doc:
    """Object table + connection graph of a parsed FBX file."""

    def __init__(self, root: FNode):
        objs = root.find("Objects")
        if objs is None:
            raise ValueError("FBX file has no Objects section")
        self.objects = {o.props[0]: o for o in objs.children if o.props}
        self.templates = {}
        defs = root.find("Definitions")
        for ot in (defs.find_all("ObjectType") if defs is not None else []):
            tpl = ot.find("PropertyTemplate")
            if tpl is not None and ot.props:
                self.templates[ot.props[0]] = _props(tpl)
        self.links: list[tuple[int, int, str]] = []  # (child, parent, property)
        conns = root.find("Connections")
        for c in (conns.children if conns is not None else []):
            if len(c.props) >= 3:
                self.links.append((c.props[1], c.props[2], c.props[3] if len(c.props) > 3 else ""))

    def props(self, obj: FNode) -> dict:
        return _props(obj, self.templates.get(obj.name))

    def children(self, parent: int, kind: str | None = None) -> list[tuple[int, str]]:
        return [(c, p) for c, par, p in self.links if par == parent and c in self.objects
                and (kind is None or self.objects[c].name == kind)]

    def parents(self, child: int, kind: str | None = None) -> list[tuple[int, str]]:
        return [(par, p) for c, par, p in self.links if c == child and par in self.objects
                and (kind is None or self.objects[par].name == kind)]


def _short(name: str) -> str:
    return name.split("::", 1)[1] if "::" in name else name


def _layer(geom: FNode, kind: str, data: str, index: str) -> list[tuple[int, np.ndarray, FNode]]:
    """All layer elements of a kind as (set index, per-corner values or per-polygon values, element)."""
    out = []
    for el in geom.find_all(kind):
        vals = el.value(data)
        if vals is None:
            continue
        out.append((el.props[0] if el.props else 0, np.asarray(vals), el))
    return sorted(out, key=lambda x: x[0])


def _per_corner(el: FNode, vals: np.ndarray, width: int, cp: np.ndarray, poly: np.ndarray, index: str) -> np.ndarray:
    """Expand a layer element to one row per polygon corner."""
    vals = vals.reshape(-1, width)
    mapping = str(el.value("MappingInformationType", "ByPolygonVertex"))
    ref = str(el.value("ReferenceInformationType", "Direct"))
    if mapping in ("ByVertice", "ByVertex", "ByControlPoint"):
        key = cp
    elif mapping == "ByPolygon":
        key = poly
    elif mapping == "AllSame":
        key = np.zeros(len(cp), np.int64)
    else:
        key = np.arange(len(cp))
    if ref in ("IndexToDirect", "Index"):
        idx = np.asarray(el.value(index), np.int64)
        key = idx[np.clip(key, 0, len(idx) - 1)]
    return vals[np.clip(key, 0, len(vals) - 1)]


def _mesh(geom: FNode, name: str, slots: list[int], gmat: np.ndarray, c: np.ndarray):
    """Geometry -> (Mesh with per-corner-welded vertices, control point of each vertex)."""
    cps = np.asarray(geom.value("Vertices"), float).reshape(-1, 3)
    pvi = np.asarray(geom.value("PolygonVertexIndex"), np.int64)
    if len(cps) == 0 or len(pvi) == 0:
        return None, None
    ends = pvi < 0
    cp = np.where(ends, ~pvi, pvi)
    poly = np.concatenate([[0], np.cumsum(ends)[:-1]])
    starts = np.flatnonzero(np.concatenate([[True], ends[:-1]]))
    # fan triangulation: corners k = 1 .. n-2 of each polygon give (start, k, k+1)
    k = np.arange(len(cp)) - starts[poly]
    nxt_same = np.concatenate([poly[1:] == poly[:-1], [False]])
    mid = np.flatnonzero((k >= 1) & nxt_same)
    tri_corners = np.stack([starts[poly[mid]], mid, mid + 1], 1)
    tri_poly = poly[mid]
    cols = [cp[:, None].astype(float)]
    normals = _layer(geom, "LayerElementNormal", "Normals", "NormalsIndex")
    nrm = _per_corner(normals[0][2], normals[0][1], 3, cp, poly, "NormalsIndex") if normals else None
    uv_sets = [_per_corner(el, v, 2, cp, poly, "UVIndex") for _, v, el in _layer(geom, "LayerElementUV", "UV", "UVIndex")]
    colors = _layer(geom, "LayerElementColor", "Colors", "ColorIndex")
    col = _per_corner(colors[0][2], colors[0][1], 4, cp, poly, "ColorIndex") if colors else None
    for extra in ([nrm] if nrm is not None else []) + uv_sets + ([col] if col is not None else []):
        cols.append(np.round(extra, 6))
    key = np.concatenate(cols, 1)
    used = np.unique(tri_corners)
    uniq, first, inv = np.unique(key[used], axis=0, return_index=True, return_inverse=True)
    corner_to_vert = np.full(len(cp), -1, np.int64)
    corner_to_vert[used] = inv.ravel()
    src = used[first]  # one representative corner per output vertex
    m3 = c[:3, :3] @ gmat[:3, :3]
    pos = cps[cp[src]] @ m3.T + (c[:3, :3] @ gmat[:3, 3])
    faces = corner_to_vert[tri_corners].astype(np.int32)
    if np.linalg.det(c[:3, :3]) < 0:
        faces = faces[:, ::-1].copy()
    mesh = Mesh(name, pos.astype(np.float32), faces)
    if nrm is not None:
        nm = nrm[src] @ np.linalg.inv(m3).T
        mesh.normals = (nm / np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    mesh.uvs = [np.stack([u[src, 0], 1.0 - u[src, 1]], 1).astype(np.float32) for u in uv_sets]
    if col is not None:
        mesh.colors = col[src].astype(np.float32)
    mats = geom.find("LayerElementMaterial")
    local = np.zeros(len(tri_poly), np.int64)
    if mats is not None and mats.value("Materials") is not None:
        per_poly = np.asarray(mats.value("Materials"), np.int64)
        if str(mats.value("MappingInformationType", "")) == "AllSame" or len(per_poly) == 1:
            local[:] = per_poly[0] if len(per_poly) else 0
        else:
            local = per_poly[np.clip(tri_poly, 0, len(per_poly) - 1)]
    slot_arr = np.asarray(slots or [0], np.int32)
    mesh.face_materials = slot_arr[np.clip(local, 0, len(slot_arr) - 1)]
    return mesh, cp[src]


def _texture(doc: _Doc, tid: int, model_dir: Path) -> Texture:
    tex = doc.objects[tid]
    refs = [str(tex.value("RelativeFilename", "")), str(tex.value("FileName", ""))]
    videos = [doc.objects[v] for v, _ in doc.children(tid, "Video")]
    for v in videos:
        refs += [str(v.value("RelativeFilename", "")), str(v.value("Filename", ""))]
    name = _short(tex.props[1]) if len(tex.props) > 1 else "texture"
    for ref in refs:
        found = find_texture(ref, model_dir) if ref else None
        if found:
            return Texture(path=found, name=name)
    for v in videos:
        content = v.value("Content")
        if isinstance(content, (bytes, bytearray)) and content:
            try:
                from PIL import Image
                with Image.open(io.BytesIO(content)) as im:
                    return Texture(data=np.asarray(im.convert("RGBA"), np.float32) / 255.0, name=name)
            except (OSError, ValueError) as exc:
                log.warning("embedded texture %s unreadable: %s", name, exc)
    ref = next((r for r in refs if r), name)
    log.warning("texture not found: %s", ref)
    return Texture(path=ref, name=name)


def _material(doc: _Doc, mid: int, model_dir: Path) -> Material:
    obj = doc.objects[mid]
    p = doc.props(obj)
    rgb = _vec(p, "DiffuseColor", _vec(p, "Diffuse", (0.8, 0.8, 0.8)))
    alpha = _num(p, "Opacity", 1.0 - _num(p, "TransparencyFactor", 0.0))
    alpha = min(max(alpha, 0.0), 1.0)
    em = _vec(p, "EmissiveColor", (0, 0, 0)) * _num(p, "EmissiveFactor", 1.0)
    mat = Material(name=_short(obj.props[1]), base_color=(*rgb, alpha), emissive=tuple(em))
    mat.metallic = min(max(_num(p, "ReflectionFactor", 0.0), 0.0), 1.0) if "Maya|metalness" not in p \
        else _num(p, "Maya|metalness", 0.0)
    for tid, slot in doc.children(mid, "Texture"):
        attr = TEX_SLOTS.get(slot)
        if attr is None or getattr(mat, attr) is not None:
            continue
        setattr(mat, attr, _texture(doc, tid, model_dir))
    if mat.metallic_tex is not None:
        mat.metallic_channel = 0
    if mat.opacity_tex is not None:
        if mat.base_color_tex is not None and mat.opacity_tex.path == mat.base_color_tex.path:
            mat.opacity_tex = None  # alpha lives in the colour map's A channel
        mat.alpha_mode = "MASK"
    elif alpha < 0.999:
        mat.alpha_mode = "BLEND"
    return mat


def _curve(doc: _Doc, cid: int) -> tuple[np.ndarray, np.ndarray]:
    c = doc.objects[cid]
    t = np.asarray(c.value("KeyTime", np.zeros(0)), np.int64).astype(np.float64) / TICKS
    v = np.asarray(c.value("KeyValueFloat", np.zeros(0)), np.float64)
    n = min(len(t), len(v))
    return t[:n], v[:n]


def _animation(doc: _Doc, model_ids: dict, model_props: dict, c: np.ndarray) -> list[AnimationClip]:
    """One clip per AnimationStack (first layer), each node sampled at the union of its key times.
    shortcut: curves are evaluated linearly (tangents ignored); exporters that bake every frame match exactly."""
    ci = np.linalg.inv(c)
    clips = []
    for sid, stack in doc.objects.items():
        if stack.name != "AnimationStack":
            continue
        per_node: dict[int, dict] = {}
        for lid, _ in doc.children(sid, "AnimationLayer")[:1]:
            for cnid, _ in doc.children(lid, "AnimationCurveNode"):
                cn = doc.objects[cnid]
                targets = [(m, prop) for m, prop in doc.parents(cnid, "Model") if prop in LCL and m in model_ids]
                if not targets:
                    continue
                mid, prop = targets[0]
                defaults = _props(cn)
                comps = {}
                for k, axis in enumerate("XYZ"):
                    curves = [cid for cid, slot in doc.children(cnid, "AnimationCurve") if slot.endswith(axis)]
                    if curves:
                        comps[k] = _curve(doc, curves[0])
                    elif f"d|{axis}" in defaults:
                        comps[k] = float(defaults[f"d|{axis}"][0])
                per_node.setdefault(mid, {})[prop] = comps
        channels = []
        for mid, props in per_node.items():
            times = np.unique(np.concatenate([v[0] for comps in props.values() for v in comps.values()
                                              if isinstance(v, tuple)] or [np.zeros(1)]))
            p = model_props[mid]
            base = {"Lcl Translation": _vec(p, "Lcl Translation", (0, 0, 0)), "Lcl Rotation": _vec(p, "Lcl Rotation", (0, 0, 0)),
                    "Lcl Scaling": _vec(p, "Lcl Scaling", (1, 1, 1))}
            vals = {k: np.repeat(v[None], len(times), 0) for k, v in base.items()}
            for prop, comps in props.items():
                for axis, v in comps.items():
                    vals[prop][:, axis] = np.interp(times, v[0], v[1]) if isinstance(v, tuple) and len(v[0]) else \
                        (v if not isinstance(v, tuple) else vals[prop][:, axis])
            trs = [mathutil.decompose(c @ local_matrix(p, vals["Lcl Translation"][i], vals["Lcl Rotation"][i],
                                                       vals["Lcl Scaling"][i]) @ ci) for i in range(len(times))]
            t_arr, q_arr, s_arr = (np.array([x[k] for x in trs]) for k in range(3))
            for i in range(1, len(q_arr)):  # keep quaternions on one hemisphere for clean interpolation
                if np.dot(q_arr[i], q_arr[i - 1]) < 0:
                    q_arr[i] = -q_arr[i]
            node = model_ids[mid]
            animated = {LCL[k] for k in props}
            if animated & {"rotation", "scale"} and any(np.any(_vec(p, n, (0, 0, 0))) for n in
                                                       ("RotationPivot", "ScalingPivot", "RotationOffset", "ScalingOffset")):
                animated.add("translation")
            for path, arr in (("translation", t_arr), ("rotation", q_arr), ("scale", s_arr)):
                if path in animated:
                    channels.append(Channel(node, path, times.copy(), arr))
        if channels:
            start = min(ch.times[0] for ch in channels)
            for ch in channels:
                ch.times = ch.times - start
            clips.append(AnimationClip(_short(stack.props[1]) if len(stack.props) > 1 else "clip", channels))
    return clips


def read_fbx(path: str | Path) -> Scene:
    """Load an FBX 7.x file (binary or ASCII). Raises ValueError for unsupported or broken files."""
    path = Path(path)
    root = parse(path.read_bytes())
    head = root.find("FBXHeaderExtension")
    version = int(head.value("FBXVersion", root.props[0])) if head is not None else int(root.props[0])
    if version < 7000:
        raise ValueError(f"FBX version {version} is too old (7.0 or newer needed); re-export from your DCC")
    doc = _Doc(root)
    gs = root.find("GlobalSettings")
    c = _axis_matrix(_props(gs))
    ci = np.linalg.inv(c)
    scene = Scene(source_path=str(path))
    model_ids: dict[int, int] = {}
    model_props: dict[int, dict] = {}
    for oid, obj in doc.objects.items():
        if obj.name == "Model":
            model_ids[oid] = len(scene.nodes)
            model_props[oid] = doc.props(obj)
            scene.nodes.append(Node(_short(obj.props[1]) if len(obj.props) > 1 else f"node{oid}"))
    for oid, idx in model_ids.items():
        parents = [p for p, prop in doc.parents(oid, "Model") if not prop]
        if parents:
            scene.nodes[idx].parent = model_ids[parents[0]]
        n = scene.nodes[idx]
        n.translation, n.rotation, n.scale = mathutil.decompose(c @ local_matrix(model_props[oid]) @ ci)
    mat_index: dict[int, int] = {}
    model_dir = path.parent
    for oid in model_ids:
        for gid, _ in doc.children(oid, "Geometry"):
            geom = doc.objects[gid]
            if len(geom.props) > 2 and geom.props[2] != "Mesh":
                continue
            slots = []
            for mid, _ in doc.children(oid, "Material"):
                if mid not in mat_index:
                    mat_index[mid] = len(scene.materials)
                    scene.materials.append(_material(doc, mid, model_dir))
                slots.append(mat_index[mid])
            if not slots:
                if "__default" not in mat_index:
                    mat_index["__default"] = len(scene.materials)
                    scene.materials.append(Material(name="default"))
                slots = [mat_index["__default"]]
            gmat = _geometric(model_props[oid])
            mesh, vert_cp = _mesh(geom, _short(geom.props[1]) if len(geom.props) > 1 else "mesh", slots, gmat, c)
            if mesh is None:
                continue
            node = scene.nodes[model_ids[oid]]
            node.mesh = len(scene.meshes)
            scene.meshes.append(mesh)
            _skin(doc, gid, mesh, vert_cp, node, model_ids, scene, c @ np.linalg.inv(gmat) @ ci, ci)
    scene.clips = _animation(doc, model_ids, model_props, c)
    log.info("read %s: %s", path.name, scene.summary())
    return scene


def _skin(doc, gid, mesh, vert_cp, node, model_ids, scene, geo_fix, ci) -> None:
    """Attach skin clusters of a geometry: top-4 influences per vertex, IBM = C·T·G⁻¹·C⁻¹.
    In the file, a cluster's Transform is already mesh-to-bone (TL⁻¹·MeshGlobal); the FBX SDK's
    GetTransformMatrix() multiplies TransformLink back in, which is why its docs call it the mesh global."""
    for skid, _ in doc.children(gid, "Deformer"):
        if len(doc.objects[skid].props) > 2 and doc.objects[skid].props[2] != "Skin":
            continue
        joints, ibms, cps, js, ws = [], [], [], [], []
        c = np.linalg.inv(ci)
        for clid, _ in doc.children(skid, "Deformer"):
            cl = doc.objects[clid]
            bones = [m for m, _ in doc.children(clid, "Model")]
            if not bones or bones[0] not in model_ids:
                continue
            t = np.asarray(cl.value("Transform", np.eye(4).ravel()), float).reshape(4, 4).T
            j = len(joints)
            joints.append(model_ids[bones[0]])
            ibms.append(c @ t @ ci @ geo_fix)
            idx = cl.value("Indexes")
            if idx is not None and len(idx):
                cps.append(np.asarray(idx, np.int64))
                ws.append(np.asarray(cl.value("Weights"), float)[:len(idx)])
                js.append(np.full(len(idx), j, np.int64))
        if not joints:
            continue
        n_cp = int(max(vert_cp.max() + 1, max((a.max() + 1 for a in cps), default=0)))
        cj = np.zeros((n_cp, 4), np.int64)
        cw = np.zeros((n_cp, 4), float)
        if cps:
            cp_all, j_all, w_all = np.concatenate(cps), np.concatenate(js), np.concatenate(ws)
            order = np.lexsort((-w_all, cp_all))
            cp_all, j_all, w_all = cp_all[order], j_all[order], w_all[order]
            first = np.searchsorted(cp_all, cp_all)
            rank = np.arange(len(cp_all)) - first
            keep = rank < 4
            cj[cp_all[keep], rank[keep]] = j_all[keep]
            cw[cp_all[keep], rank[keep]] = w_all[keep]
        total = cw.sum(1, keepdims=True)
        cw = np.where(total > 0, cw / np.maximum(total, 1e-12), np.array([1.0, 0, 0, 0]))
        mesh.joints = cj[vert_cp].astype(np.int32)
        mesh.weights = cw[vert_cp].astype(np.float32)
        node.skin = len(scene.skins)
        scene.skins.append(Skin(joints, np.stack(ibms), name=_short(doc.objects[skid].props[1])))
        return


# ------------------------------------------------------------------------------------------- writing

class _Ids:
    def __init__(self):
        self.next = 1_000_000

    def __call__(self) -> int:
        self.next += 1
        return self.next


def _P(name: str, t1: str, t2: str, flags: str, *vals) -> FNode:
    conv = []
    for v in vals:
        if isinstance(v, (bool, str)) or hasattr(v, "code"):
            conv.append(v)
        elif isinstance(v, (int, np.integer)):
            conv.append(int(v))
        else:
            conv.append(float(v))
    return FNode("P", [name, t1, t2, flags, *conv])


def _p70(*ps: FNode) -> FNode:
    return FNode("Properties70", [], list(ps))


def _quat_to_euler_xyz(q: np.ndarray) -> np.ndarray:
    """Quaternion(s) (..., 4) -> Euler XYZ degrees (M = Rz·Ry·Rx)."""
    m = mathutil.quat_to_mat3(q)
    sy = np.clip(-m[..., 2, 0], -1, 1)
    ry = np.arcsin(sy)
    ok = np.abs(np.cos(ry)) > 1e-6
    rx = np.where(ok, np.arctan2(m[..., 2, 1], m[..., 2, 2]), np.arctan2(-m[..., 1, 2], m[..., 1, 1]))
    rz = np.where(ok, np.arctan2(m[..., 1, 0], m[..., 0, 0]), 0.0)
    return np.degrees(np.stack([rx, ry, rz], -1))


def _model_node(mid: int, node: Node, kind: str) -> FNode:
    rot = _quat_to_euler_xyz(np.asarray(node.rotation, float))
    m = FNode("Model", [i64(mid), f"Model::{node.name}", kind])
    m.add("Version", 232)
    m.children.append(_p70(_P("RotationActive", "bool", "", "", 1), _P("InheritType", "enum", "", "", 1),
                           _P("DefaultAttributeIndex", "int", "Integer", "", 0),
                           _P("Lcl Translation", "Lcl Translation", "", "A", *node.translation),
                           _P("Lcl Rotation", "Lcl Rotation", "", "A", *rot),
                           _P("Lcl Scaling", "Lcl Scaling", "", "A", *node.scale)))
    m.add("Shading", True)
    m.add("Culling", "CullingOff")
    return m


def _geometry_node(gid: int, mesh: Mesh, local_slots: np.ndarray) -> FNode:
    idx = np.asarray(mesh.indices, np.int64)
    pvi = idx.copy()
    pvi[:, 2] = ~pvi[:, 2]
    g = FNode("Geometry", [i64(gid), f"Geometry::{mesh.name}", "Mesh"])
    g.children.append(_p70())
    g.add("GeometryVersion", 124)
    g.add("Vertices", np.asarray(mesh.positions, np.float64).ravel())
    g.add("PolygonVertexIndex", pvi.astype(np.int32).ravel())
    layer = FNode("Layer", [0], [FNode("Version", [100])])
    nrm = mesh.ensure_normals()
    el = g.add("LayerElementNormal", 0)
    el.add("Version", 101), el.add("Name", ""), el.add("MappingInformationType", "ByPolygonVertex")
    el.add("ReferenceInformationType", "Direct"), el.add("Normals", np.asarray(nrm, np.float64)[idx.ravel()].ravel())
    layer.add("LayerElement", children=[FNode("Type", ["LayerElementNormal"]), FNode("TypedIndex", [0])])
    layers = [layer]
    for k, uv in enumerate(mesh.uvs):
        el = g.add("LayerElementUV", k)
        el.add("Version", 101), el.add("Name", "UVMap" if k == 0 else f"UVMap{k}")
        el.add("MappingInformationType", "ByPolygonVertex"), el.add("ReferenceInformationType", "IndexToDirect")
        el.add("UV", np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).astype(np.float64).ravel())
        el.add("UVIndex", idx.astype(np.int32).ravel())
        if k >= len(layers):
            layers.append(FNode("Layer", [k], [FNode("Version", [100])]))
        layers[k].add("LayerElement", children=[FNode("Type", ["LayerElementUV"]), FNode("TypedIndex", [k])])
    if mesh.colors is not None:
        el = g.add("LayerElementColor", 0)
        el.add("Version", 101), el.add("Name", "Col"), el.add("MappingInformationType", "ByPolygonVertex")
        el.add("ReferenceInformationType", "IndexToDirect")
        el.add("Colors", np.asarray(mesh.colors, np.float64).ravel()), el.add("ColorIndex", idx.astype(np.int32).ravel())
        layer.add("LayerElement", children=[FNode("Type", ["LayerElementColor"]), FNode("TypedIndex", [0])])
    el = g.add("LayerElementMaterial", 0)
    el.add("Version", 101), el.add("Name", "")
    same = len(local_slots) == 0 or np.all(local_slots == local_slots[0])
    el.add("MappingInformationType", "AllSame" if same else "ByPolygon")
    el.add("ReferenceInformationType", "IndexToDirect")
    el.add("Materials", (local_slots[:1] if same else local_slots).astype(np.int32) if len(local_slots) else np.zeros(1, np.int32))
    layer.add("LayerElement", children=[FNode("Type", ["LayerElementMaterial"]), FNode("TypedIndex", [0])])
    g.children += layers
    return g


def _material_node(mid: int, mat: Material) -> FNode:
    r, g_, b, a = (float(x) for x in mat.base_color)
    m = FNode("Material", [i64(mid), f"Material::{mat.name}", ""])
    m.add("Version", 102)
    m.add("ShadingModel", "lambert")
    m.add("MultiLayer", 0)
    m.children.append(_p70(_P("DiffuseColor", "Color", "", "A", r, g_, b), _P("DiffuseFactor", "Number", "", "A", 1.0),
                           _P("TransparencyFactor", "Number", "", "A", 1.0 - a), _P("Opacity", "double", "Number", "", a),
                           _P("EmissiveColor", "Color", "", "A", *mat.emissive), _P("EmissiveFactor", "Number", "", "A", 1.0),
                           _P("AmbientColor", "Color", "", "A", 0.0, 0.0, 0.0)))
    return m


def _texture_nodes(tid: int, vid: int, name: str, fname: str, out_dir: Path) -> list[FNode]:
    absolute = str((out_dir / fname).resolve())
    t = FNode("Texture", [i64(tid), f"Texture::{name}", ""])
    t.add("Type", "TextureVideoClip"), t.add("Version", 202), t.add("TextureName", f"Texture::{name}")
    t.children.append(_p70(_P("UseMaterial", "bool", "", "", 1)))
    t.add("Media", f"Video::{name}"), t.add("FileName", absolute), t.add("RelativeFilename", fname)
    t.add("ModelUVTranslation", 0.0, 0.0), t.add("ModelUVScaling", 1.0, 1.0)
    t.add("Texture_Alpha_Source", "None"), t.add("Cropping", 0, 0, 0, 0)
    v = FNode("Video", [i64(vid), f"Video::{name}", "Clip"])
    v.add("Type", "Clip")
    v.children.append(_p70(_P("Path", "KString", "XRefUrl", "", absolute)))
    v.add("UseMipMap", 0), v.add("Filename", absolute), v.add("RelativeFilename", fname)
    return [t, v]


def _matrix(m: np.ndarray) -> np.ndarray:
    return np.asarray(m, np.float64).T.ravel()  # FBX stores column-major (translation at 12..14)


def _curve_nodes(ids: _Ids, ch: Channel, model_id: int, layer_id: int, objs: list, conns: list) -> None:
    prop = {"translation": "Lcl Translation", "rotation": "Lcl Rotation", "scale": "Lcl Scaling"}[ch.path]
    vals = np.asarray(ch.values, float)
    if ch.path == "rotation":
        vals = np.degrees(np.unwrap(np.radians(_quat_to_euler_xyz(vals)), axis=0))
    cnid = ids()
    short = {"translation": "T", "rotation": "R", "scale": "S"}[ch.path]
    objs.append(FNode("AnimationCurveNode", [i64(cnid), f"AnimCurveNode::{short}", ""],
                      [_p70(*[_P(f"d|{a}", "Number", "", "A", vals[0, k]) for k, a in enumerate("XYZ")])]))
    conns.append(FNode("C", ["OO", i64(cnid), i64(layer_id)]))
    conns.append(FNode("C", ["OP", i64(cnid), i64(model_id), prop]))
    flag = 0x2 if ch.interpolation == "STEP" else 0x4
    times = np.rint(np.asarray(ch.times, float) * TICKS).astype(np.int64)
    for k, axis in enumerate("XYZ"):
        cid = ids()
        c = FNode("AnimationCurve", [i64(cid), "AnimCurve::", ""])
        c.add("Default", float(vals[0, k])), c.add("KeyVer", 4009)
        c.add("KeyTime", times), c.add("KeyValueFloat", vals[:, k].astype(np.float32))
        c.add("KeyAttrFlags", np.array([flag], np.int32))
        c.add("KeyAttrDataFloat", np.array([0, 0, 0, 0], np.float32))
        c.add("KeyAttrRefCount", np.array([len(times)], np.int32))
        objs.append(c)
        conns.append(FNode("C", ["OP", i64(cid), i64(cnid), f"d|{axis}"]))


def _global_settings(up_axis: str, unit_cm: float, duration: float) -> FNode:
    up, front, front_sign = (2, 1, -1) if up_axis == "z" else (1, 2, 1)
    g = FNode("GlobalSettings")
    g.add("Version", 1000)
    g.children.append(_p70(
        _P("UpAxis", "int", "Integer", "", up), _P("UpAxisSign", "int", "Integer", "", 1),
        _P("FrontAxis", "int", "Integer", "", front), _P("FrontAxisSign", "int", "Integer", "", front_sign),
        _P("CoordAxis", "int", "Integer", "", 0), _P("CoordAxisSign", "int", "Integer", "", 1),
        _P("OriginalUpAxis", "int", "Integer", "", up), _P("OriginalUpAxisSign", "int", "Integer", "", 1),
        _P("UnitScaleFactor", "double", "Number", "", float(unit_cm)),
        _P("OriginalUnitScaleFactor", "double", "Number", "", float(unit_cm)),
        _P("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0),
        _P("DefaultCamera", "KString", "", "", "Producer Perspective"),
        _P("TimeMode", "enum", "", "", 11), _P("TimeProtocol", "enum", "", "", 2),
        _P("SnapOnFrameMode", "enum", "", "", 0),
        _P("TimeSpanStart", "KTime", "Time", "", i64(0)),
        _P("TimeSpanStop", "KTime", "Time", "", i64(int(round(duration * TICKS)))),
        _P("CustomFrameRate", "double", "Number", "", 30.0)))
    return g


def _header() -> list[FNode]:
    stamp = FNode("CreationTimeStamp", [], [FNode(k, [v]) for k, v in
                  (("Version", 1000), ("Year", 1970), ("Month", 1), ("Day", 1), ("Hour", 10), ("Minute", 0),
                   ("Second", 0), ("Millisecond", 0))])
    head = FNode("FBXHeaderExtension", [], [FNode("FBXHeaderVersion", [1003]), FNode("FBXVersion", [7400]),
                                             FNode("EncryptionType", [0]), stamp, FNode("Creator", ["ZF Crunch"])])
    return [head, FNode("FileId", [FILE_ID]), FNode("CreationTime", [TIME_ID]), FNode("Creator", ["ZF Crunch"])]


def write_fbx(scene: Scene, path: str | Path, up_axis: str = "y", unit_cm: float = 100.0,
              indexed_palette: np.ndarray | None = None) -> list[str]:
    """Write a binary FBX 7.4. The scene must already be in the target axes/units (export.prepare does it);
    up_axis/unit_cm only describe them in GlobalSettings. Textures are written next to the file."""
    from .io_obj import save_texture
    path = Path(path)
    out_dir = path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = _Ids()
    objs: list[FNode] = []
    conns: list[FNode] = []
    world = scene.world_matrices()
    limbs = {j for s in scene.skins for j in s.joints}
    node_ids = [ids() for _ in scene.nodes]
    for i, n in enumerate(scene.nodes):
        kind = "Mesh" if n.mesh is not None else ("LimbNode" if i in limbs else "Null")
        if kind != "Mesh":
            aid = ids()
            attr = FNode("NodeAttribute", [i64(aid), f"NodeAttribute::{n.name}", kind])
            attr.add("TypeFlags", "Skeleton" if kind == "LimbNode" else "Null")
            objs.append(attr)
            conns.append(FNode("C", ["OO", i64(aid), i64(node_ids[i])]))
        objs.append(_model_node(node_ids[i], n, kind))
        conns.append(FNode("C", ["OO", i64(node_ids[i]), i64(node_ids[n.parent] if n.parent >= 0 else 0)]))
    mat_ids = {}
    tex_files: dict[int, tuple[int, str]] = {}
    for k, mat in enumerate(scene.materials):
        mat_ids[k] = ids()
        objs.append(_material_node(mat_ids[k], mat))
        tex = mat.base_color_tex
        if tex is None or (tex.data is None and tex.missing):
            continue
        if id(tex) not in tex_files:
            stem = path.stem if not tex_files else f"{path.stem}_{len(tex_files)}"
            fname = save_texture(tex, out_dir, stem, indexed_palette)
            tid, vid = ids(), ids()
            objs += _texture_nodes(tid, vid, Path(fname).stem, fname, out_dir)
            conns.append(FNode("C", ["OO", i64(vid), i64(tid)]))
            tex_files[id(tex)] = (tid, fname)
        tid = tex_files[id(tex)][0]
        conns.append(FNode("C", ["OP", i64(tid), i64(mat_ids[k]), "DiffuseColor"]))
        if mat.transparent:
            conns.append(FNode("C", ["OP", i64(tid), i64(mat_ids[k]), "TransparentColor"]))
    pose_nodes = []
    for i in scene.mesh_nodes():
        n = scene.nodes[i]
        mesh = scene.meshes[n.mesh]
        fm = mesh.face_materials if mesh.face_materials is not None else np.zeros(len(mesh.indices), np.int32)
        used = sorted(set(int(x) for x in np.unique(fm))) or [0]
        local = np.searchsorted(np.array(used), fm).astype(np.int32)
        gid = ids()
        objs.append(_geometry_node(gid, mesh, local))
        conns.append(FNode("C", ["OO", i64(gid), i64(node_ids[i])]))
        for m in used:
            if m in mat_ids:
                conns.append(FNode("C", ["OO", i64(mat_ids[m]), i64(node_ids[i])]))
        if n.skin is not None and mesh.joints is not None and n.skin < len(scene.skins):
            pose_nodes += _write_skin(ids, scene.skins[n.skin], mesh, world[i], gid, node_ids, objs, conns)
            pose_nodes.append((node_ids[i], world[i]))
    if pose_nodes:
        seen, uniq = set(), []
        for nid, m in pose_nodes:
            if nid not in seen:
                seen.add(nid)
                uniq.append((nid, m))
        pose = FNode("Pose", [i64(ids()), "Pose::BIND_POSES", "BindPose"])
        pose.add("Type", "BindPose"), pose.add("Version", 100), pose.add("NbPoseNodes", len(uniq))
        for nid, m in uniq:
            pose.add("PoseNode", children=[FNode("Node", [i64(nid)]), FNode("Matrix", [_matrix(m)])])
        objs.append(pose)
    takes = FNode("Takes", [], [FNode("Current", [""])])
    duration = 0.0
    for clip in scene.clips:
        if not clip.channels:
            continue
        sid, lid = ids(), ids()
        end = int(round(clip.duration * TICKS))
        duration = max(duration, clip.duration)
        objs.append(FNode("AnimationStack", [i64(sid), f"AnimStack::{clip.name}", ""], [_p70(
            _P("LocalStart", "KTime", "Time", "", i64(0)), _P("LocalStop", "KTime", "Time", "", i64(end)),
            _P("ReferenceStart", "KTime", "Time", "", i64(0)), _P("ReferenceStop", "KTime", "Time", "", i64(end)))]))
        objs.append(FNode("AnimationLayer", [i64(lid), "AnimLayer::BaseLayer", ""]))
        conns.append(FNode("C", ["OO", i64(lid), i64(sid)]))
        for ch in clip.channels:
            if len(ch.times):
                _curve_nodes(ids, ch, node_ids[ch.node], lid, objs, conns)
        takes.add("Take", clip.name, children=[FNode("FileName", [f"{clip.name}.tak"]),
                                                FNode("LocalTime", [i64(0), i64(end)]),
                                                FNode("ReferenceTime", [i64(0), i64(end)])])
    counts: dict[str, int] = {}
    for o in objs:
        counts[o.name] = counts.get(o.name, 0) + 1
    defs = FNode("Definitions", [], [FNode("Version", [100]), FNode("Count", [sum(counts.values()) + 1]),
                                     FNode("ObjectType", ["GlobalSettings"], [FNode("Count", [1])])])
    for name, n in counts.items():
        defs.add("ObjectType", name, children=[FNode("Count", [n])])
    doc = FNode("Document", [i64(ids()), "Scene", "Scene"], [_p70(
        _P("SourceObject", "object", "", ""), _P("ActiveAnimStackName", "KString", "", "",
                                                  scene.clips[0].name if scene.clips else "")),
        FNode("RootNode", [i64(0)])])
    root = FNode("", [], _header() + [
        _global_settings(up_axis, unit_cm, duration),
        FNode("Documents", [], [FNode("Count", [1]), doc]),
        FNode("References"), defs,
        FNode("Objects", [], objs), FNode("Connections", [], conns), takes])
    path.write_bytes(write_binary(root))
    log.info("wrote %s (%d objects)", path, len(objs))
    return []


def _write_skin(ids: _Ids, skin: Skin, mesh: Mesh, mesh_world: np.ndarray, gid: int, node_ids: list,
                objs: list, conns: list) -> list[tuple[int, np.ndarray]]:
    """Skin deformer + one cluster per joint: Transform (file semantics: mesh-to-bone) = IBM,
    TransformLink = bone global at bind = MeshGlobal·IBM⁻¹."""
    skid = ids()
    sk = FNode("Deformer", [i64(skid), f"Deformer::{skin.name}", "Skin"])
    sk.add("Version", 101), sk.add("Link_DeformAcuracy", 50.0)
    objs.append(sk)
    conns.append(FNode("C", ["OO", i64(skid), i64(gid)]))
    pose = []
    joints = np.asarray(mesh.joints)
    weights = np.asarray(mesh.weights, float)
    for k, j in enumerate(skin.joints):
        mask = (joints == k) & (weights > 0)
        verts = np.flatnonzero(mask.any(1))
        w = (weights * mask).sum(1)[verts]
        tl = mesh_world @ np.linalg.inv(skin.inverse_bind[k])
        clid = ids()
        cl = FNode("Deformer", [i64(clid), f"SubDeformer::{skin.name}_{k}", "Cluster"])
        cl.add("Version", 100), cl.add("UserData", "", "")
        cl.add("Indexes", verts.astype(np.int32)), cl.add("Weights", w.astype(np.float64))
        cl.add("Transform", _matrix(skin.inverse_bind[k])), cl.add("TransformLink", _matrix(tl))
        objs.append(cl)
        conns.append(FNode("C", ["OO", i64(clid), i64(skid)]))
        conns.append(FNode("C", ["OO", i64(node_ids[j]), i64(clid)]))
        pose.append((node_ids[j], tl))
    return pose
