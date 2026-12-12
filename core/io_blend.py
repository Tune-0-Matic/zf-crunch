""".blend reader (static meshes): Blender 2.8x–5.x files, no Blender needed.

Reads mesh objects with their object transforms, UVs, vertex colours, material slots, Principled /
Diffuse / Emission node graphs (colour, alpha, normal, metallic, emission, AO images), packed and
external images, and the Mirror modifier. Converts Blender's Z-up to the scene's Y-up.
Static only: armatures, shape keys and other modifiers are ignored (logged)."""
from __future__ import annotations

import io
import logging
import math
from pathlib import Path

import numpy as np

from . import mathutil
from .blend_file import BlendFile
from .io_fbx import _euler
from .scene import Material, Mesh, Node, Scene, Texture
from .textures import find_texture

log = logging.getLogger(__name__)

Z_TO_Y = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # Blender (x, y, z) -> (x, z, -y)
ROT_ORDERS = {1: "XYZ", 2: "XZY", 3: "YXZ", 4: "YZX", 5: "ZXY", 6: "ZYX"}
# Blender 5.x AttrType -> (dtype, components)
ATTR_TYPES = {0: ("u1", 1), 1: ("i1", 1), 2: ("i2", 2), 3: ("i4", 1), 4: ("i4", 2), 5: ("f4", 1), 6: ("f4", 2),
              7: ("f4", 3), 8: ("f4", 16), 9: ("u1", 4), 10: ("f4", 4), 11: ("f4", 4)}
# Blender ≤4.x CustomData layer types with plain-array storage -> (dtype, components)
CD_TYPES = {48: ("f4", 3), 11: ("i4", 1), 49: ("f4", 2), 10: ("f4", 1), 47: ("f4", 4), 17: ("u1", 4),
            50: ("u1", 1), 45: ("i1", 1)}
BYTE_COLOR, FLOAT_COLOR = {("attr", 9), ("cd", 17)}, {("attr", 10), ("cd", 47)}
OB_MESH, OB_RESTRICT_VIEWPORT, OB_RESTRICT_RENDER = 1, 1, 4
COLLECTION_HIDDEN = 1 | 8  # hide in viewport | disable in renders
LAYER_COLLECTION_HIDDEN = 16 | 128  # excluded from the view layer | hidden (eye icon)
MIRROR_TYPE, MOD_MIR_AXIS = 5, (1 << 3, 1 << 4, 1 << 5)
MOD_MIR_MIRROR_U, MOD_MIR_MIRROR_V, MOD_MIR_NO_MERGE = 1 << 1, 1 << 2, 1 << 7
AO_WORDS = ("_ao", "ao_", "occlusion", "ambient")


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------- meshes

def _attributes(bf: BlendFile, me: int) -> tuple[dict, dict]:
    """Mesh attributes as {name: (domain, array, kind)} plus struct-backed legacy layers {struct: array}.
    Domains: 0 point, 1 edge, 2 face, 3 corner."""
    counts = [bf.get(me, "Mesh", k, 0) for k in ("totvert", "totedge", "totpoly", "totloop")]
    attrs, legacy = {}, {}
    if bf.has("Mesh", "attribute_storage"):
        st = bf.get(me, "Mesh", "attribute_storage")
        b = bf.deref(st, "AttributeStorage", "dna_attributes")
        size = bf.tlen[bf.types.index("Attribute")]
        for i in range(b.count if b else 0):
            a = b.offset + i * size
            name, typ = bf.string(bf.get(a, "Attribute", "name"), a), bf.get(a, "Attribute", "data_type")
            dom, single = bf.get(a, "Attribute", "domain"), bf.get(a, "Attribute", "storage_type") == 1
            holder = bf.deref(a, "Attribute", "data")
            if holder is None or typ not in ATTR_TYPES or not 0 <= dom <= 3:
                continue
            dtype, width = ATTR_TYPES[typ]
            hs = "AttributeSingle" if single else "AttributeArray"
            arr = bf.array(bf.get(holder.offset, hs, "data"), dtype, width, holder.offset)
            if arr is None or len(arr) == 0:
                continue
            arr = np.repeat(arr[:1], counts[dom], 0) if single else arr[:counts[dom]]
            attrs[name] = (dom, arr, ("attr", typ))
    for dom, cd_name in enumerate(("vdata", "edata", "pdata", "ldata")):
        cd = bf.get(me, "Mesh", cd_name)
        n = bf.get(cd, "CustomData", "totlayer", 0)
        lb = bf.deref(cd, "CustomData", "layers")
        if not n or lb is None or not bf.fields("CustomDataLayer"):
            continue
        size = bf.tlen[bf.types.index("CustomDataLayer")]
        for i in range(n):
            lay = lb.offset + i * size
            typ, name = bf.get(lay, "CustomDataLayer", "type"), bf.get(lay, "CustomDataLayer", "name", "")
            data_ptr = bf.get(lay, "CustomDataLayer", "data")
            db = bf.block(data_ptr, lay)
            if db is None:
                continue
            sname = bf.struct_of(db)
            if sname in ("MVert", "MPoly", "MLoop", "MLoopUV", "MLoopCol"):
                sa = bf.struct_array(db)[:counts[dom]]
                if sname == "MLoopUV":
                    attrs[name or "UVMap"] = (3, np.asarray(sa["uv"], np.float32), ("cd", 49))
                elif sname == "MLoopCol":
                    col = np.stack([sa[c] for c in "rgba"], 1).astype(np.uint8)
                    attrs[name or "Col"] = (3, col, ("cd", 17))
                else:
                    legacy.setdefault(sname, sa)
            elif typ in CD_TYPES:
                dtype, width = CD_TYPES[typ]
                arr = bf.array(data_ptr, dtype, width, lay)
                if arr is not None:
                    attrs.setdefault(name, (dom, arr[:counts[dom]], ("cd", typ)))
    return attrs, legacy


def _faces(bf: BlendFile, me: int, attrs: dict, legacy: dict):
    """(positions, polygon offsets, polygon sizes, corner -> vertex, per-face material, per-face sharp)."""
    if "position" in attrs:
        pos = attrs["position"][1].astype(np.float64)
    elif "MVert" in legacy:
        pos = np.asarray(legacy["MVert"]["co"], np.float64)
    else:
        return None
    if ".corner_vert" in attrs:
        corner_vert = attrs[".corner_vert"][1].astype(np.int64).ravel()
    elif "MLoop" in legacy:
        corner_vert = legacy["MLoop"]["v"].astype(np.int64)
    else:
        return None
    npoly = bf.get(me, "Mesh", "totpoly", 0)
    offs_ptr = bf.get(me, "Mesh", "poly_offset_indices", 0) if bf.has("Mesh", "poly_offset_indices") else 0
    mpoly = legacy.get("MPoly")
    if offs_ptr and bf.block(offs_ptr, me) is not None:
        o = bf.array(offs_ptr, "i4", 1, me)[:npoly + 1].astype(np.int64)
        starts, sizes = o[:-1], np.diff(o)
    elif mpoly is not None:
        starts, sizes = mpoly["loopstart"].astype(np.int64), mpoly["totloop"].astype(np.int64)
    else:
        return None
    if "material_index" in attrs:
        mat = attrs["material_index"][1].astype(np.int64).ravel()
    elif mpoly is not None:
        mat = mpoly["mat_nr"].astype(np.int64)
    else:
        mat = np.zeros(len(starts), np.int64)
    if "sharp_face" in attrs:
        sharp = attrs["sharp_face"][1].ravel().astype(bool)
    elif mpoly is not None:
        sharp = (mpoly["flag"] & 1) == 0  # ME_SMOOTH bit
    else:
        sharp = np.zeros(len(starts), bool)
    return pos, starts, sizes, corner_vert, mat[:len(starts)], sharp[:len(starts)]


def _build_mesh(name: str, bf: BlendFile, me: int) -> tuple[Mesh | None, np.ndarray | None]:
    """Blender mesh (in Blender object space) -> Mesh with per-corner-welded vertices, face slot ids."""
    attrs, legacy = _attributes(bf, me)
    got = _faces(bf, me, attrs, legacy)
    if got is None:
        return None, None
    pos, starts, sizes, corner_vert, mat, sharp = got
    ok = sizes >= 3
    poly = np.repeat(np.arange(len(starts)), np.where(ok, sizes, 0))
    within = np.arange(len(poly)) - np.repeat(np.cumsum(np.where(ok, sizes, 0)) - np.where(ok, sizes, 0), np.where(ok, sizes, 0))
    corner = starts[poly] + within
    # shortcut: polygons are fan-triangulated (exact for convex n-gons; concave n-gons may fold)
    sel = (within >= 1) & (within <= sizes[poly] - 2)
    tri = np.stack([starts[poly[sel]], corner[sel], corner[sel] + 1], 1)
    if len(tri) == 0:
        return None, None
    tri_face = poly[sel]
    uvs = [a[1] for n, a in attrs.items() if a[0] == 3 and a[1].ndim == 2 and a[1].shape[1] == 2
           and not n.startswith(".") and a[2] in (("attr", 6), ("cd", 49))]
    col_layers = [(n, a) for n, a in attrs.items() if not n.startswith(".") and a[0] in (0, 3)
                  and (a[2] in BYTE_COLOR or a[2] in FLOAT_COLOR)]
    used = np.unique(tri)
    cv = corner_vert[np.clip(used, 0, len(corner_vert) - 1)]
    face_of_corner = np.zeros(int(corner.max()) + 2, np.int64)
    face_of_corner[corner] = poly
    keys = [cv[:, None].astype(np.float64)]
    keys += [np.round(u[np.clip(used, 0, len(u) - 1)], 6) for u in uvs]
    keys.append(np.where(sharp[face_of_corner[used]], face_of_corner[used], -1)[:, None].astype(np.float64))
    _, first, inv = np.unique(np.concatenate(keys, 1), axis=0, return_index=True, return_inverse=True)
    remap = np.zeros(int(used.max()) + 1, np.int64)
    remap[used] = inv.ravel()
    src_corner = used[first]
    src_vert = corner_vert[src_corner]
    faces = remap[tri].astype(np.int32)
    mesh = Mesh(name, pos[src_vert].astype(np.float32), faces)
    mesh.uvs = [np.stack([u[src_corner, 0], 1.0 - u[src_corner, 1]], 1).astype(np.float32) for u in uvs]
    if col_layers:
        n, (dom, arr, kind) = col_layers[0]
        c = arr[src_corner] if dom == 3 else arr[src_vert]
        c = c / 255.0 if kind in BYTE_COLOR else np.concatenate([_linear_to_srgb(c[:, :3]), c[:, 3:]], 1)
        mesh.colors = c.astype(np.float32)
    # normals: smooth faces share the per-vertex normal, sharp faces use their face normal
    tri_verts = corner_vert[tri]
    vn = mathutil.vertex_normals(pos.astype(np.float32), tri_verts)
    fn = mathutil.face_normals(pos.astype(np.float32), tri_verts)
    nrm = vn[src_vert].copy()
    sharp_v = np.zeros(len(src_vert), bool)
    sharp_v[faces[sharp[tri_face]].ravel()] = True
    if sharp_v.any():
        acc = np.zeros((len(src_vert), 3))
        sf = sharp[tri_face]
        for k in range(3):
            np.add.at(acc, faces[sf, k], fn[sf])
        nrm[sharp_v] = acc[sharp_v] / np.maximum(np.linalg.norm(acc[sharp_v], axis=1, keepdims=True), 1e-12)
    mesh.normals = nrm.astype(np.float32)
    return mesh, mat[tri_face]


def _mirror(mesh: Mesh, slots: np.ndarray, flag: int, frame: np.ndarray, tol: float = 1e-3) -> tuple[Mesh, np.ndarray]:
    """Apply a Mirror modifier: one mirrored copy per enabled axis. `frame` is the mirror object's space
    in the object's local space (identity = mirror about the object's own origin). With merge on, mirrored
    faces lying on the mirror plane are dropped like Blender does (they would duplicate the originals).
    shortcut: vertices on the plane are not merged here; the pipeline's weld joins them."""
    frame_inv = np.linalg.inv(frame)
    for axis, bit in enumerate(MOD_MIR_AXIS):
        if not flag & bit:
            continue
        n = len(mesh.positions)
        flip = np.eye(4)
        flip[axis, axis] = -1
        t = frame @ flip @ frame_inv
        p = (mesh.positions.astype(np.float64) @ t[:3, :3].T + t[:3, 3]).astype(np.float32)
        nr = mesh.normals.astype(np.float64) @ np.linalg.inv(t[:3, :3])
        nr = (nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        keep = np.ones(len(mesh.indices), bool)
        if not flag & MOD_MIR_NO_MERGE:
            plane_d = np.abs(mesh.positions.astype(np.float64) @ frame_inv[:3, :3][axis] + frame_inv[axis, 3])
            keep = ~(plane_d[mesh.indices] <= tol).all(1)
        uvs = []
        for u in mesh.uvs:
            m = u.copy()
            if flag & MOD_MIR_MIRROR_U:
                m[:, 0] = 1.0 - m[:, 0]
            if flag & MOD_MIR_MIRROR_V:
                m[:, 1] = 1.0 - m[:, 1]
            uvs.append(np.concatenate([u, m]))
        out = Mesh(mesh.name, np.concatenate([mesh.positions, p]),
                   np.concatenate([mesh.indices, mesh.indices[keep, ::-1] + n]).astype(np.int32))
        out.normals = np.concatenate([mesh.normals, nr])
        out.uvs = uvs
        if mesh.colors is not None:
            out.colors = np.concatenate([mesh.colors, mesh.colors])
        mesh, slots = out, np.concatenate([slots, slots[keep]])
    return mesh, slots


# ------------------------------------------------------------------------------------------- objects

def _local_matrix(bf: BlendFile, ob: int) -> np.ndarray:
    g = lambda f, d=None: bf.get(ob, "Object", f, d)  # noqa: E731
    loc = np.asarray(g("loc"), float) + np.asarray(g("dloc", np.zeros(3)), float)
    scale = np.asarray(g("size"), float) * np.asarray(g("dscale", np.ones(3)), float)
    mode = int(g("rotmode", 1))
    if mode > 0:
        order = ROT_ORDERS.get(mode, "XYZ")
        rot = _euler(np.degrees(g("drot", np.zeros(3))), order) @ _euler(np.degrees(g("rot")), order)
    elif mode == -1:
        rot = np.eye(4)
        for axis, ang in ((g("drotAxis"), g("drotAngle", 0.0)), (g("rotAxis"), g("rotAngle", 0.0))):
            ax = np.asarray(axis if axis is not None else (0, 1, 0), float)
            if np.linalg.norm(ax) > 1e-12 and ang:
                ax = ax / np.linalg.norm(ax)
                q = np.array([*(ax * math.sin(ang / 2)), math.cos(ang / 2)])
                r = np.eye(4)
                r[:3, :3] = mathutil.quat_to_mat3(q)
                rot = rot @ r
    else:
        r = np.eye(4)
        dq, q = np.asarray(g("dquat", (1, 0, 0, 0)), float), np.asarray(g("quat"), float)  # Blender quats are wxyz
        r[:3, :3] = mathutil.quat_to_mat3(dq[[1, 2, 3, 0]]) @ mathutil.quat_to_mat3(q[[1, 2, 3, 0]])
        rot = r
    m = rot.copy()
    m[:3, :3] = rot[:3, :3] * scale[None, :]
    m[:3, 3] = loc
    return m


def _world(bf: BlendFile, ob: int, cache: dict) -> np.ndarray:
    """Object world matrix (Blender space). Files up to 3.x store the evaluated matrix (obmat: includes
    animation, constraints, drivers), so it is used as saved; newer files get it rebuilt from the
    transform fields (shortcut: their animation/constraints are not evaluated)."""
    if ob in cache:
        return cache[ob]
    if bf.has("Object", "obmat"):
        cache[ob] = np.asarray(bf.get(ob, "Object", "obmat"), float).T  # DNA stores [col][row]
        return cache[ob]
    cache[ob] = np.eye(4)  # cycle guard
    local = _local_matrix(bf, ob)
    parent = bf.block(bf.get(ob, "Object", "parent", 0))
    if parent is not None:
        # shortcut: bone/vertex parenting is treated as object parenting (static meshes only)
        pinv = np.asarray(bf.get(ob, "Object", "parentinv"), float).T  # DNA stores [col][row]
        local = _world(bf, parent.offset, cache) @ pinv @ local
    cache[ob] = local
    return local


# ------------------------------------------------------------------------------------------- materials

class _Graph:
    """A material node tree: nodes by offset, their sockets, and links by target socket."""

    def __init__(self, bf: BlendFile, tree: int):
        self.bf = bf
        self.nodes = {}
        for n in bf.listbase(tree, "bNodeTree", "nodes"):
            ins = {bf.get(s, "bNodeSocket", "name"): s for s in bf.listbase(n, "bNode", "inputs")}
            ins.update({bf.get(s, "bNodeSocket", "identifier"): s for s in bf.listbase(n, "bNode", "inputs")
                        if bf.get(s, "bNodeSocket", "identifier") not in ins})
            self.nodes[n] = (bf.get(n, "bNode", "idname"), ins)
        self.links = {}
        for ln in bf.listbase(tree, "bNodeTree", "links"):
            fn, fs, ts = (bf.deref(ln, "bNodeLink", k) for k in ("fromnode", "fromsock", "tosock"))
            if fn is not None and fs is not None and ts is not None:
                self.links[ts.offset] = (fn.offset, bf.get(fs.offset, "bNodeSocket", "name"))

    def idname(self, node: int) -> str:
        return self.nodes[node][0]

    def socket(self, node: int, *names: str) -> int | None:
        ins = self.nodes[node][1]
        return next((ins[n] for n in names if n in ins), None)

    def default(self, sock: int | None):
        if sock is None:
            return None
        b = self.bf.deref(sock, "bNodeSocket", "default_value")
        if b is None:
            return None
        sname = self.bf.struct_of(b)
        return self.bf.get(b.offset, sname, "value") if "value" in self.bf.fields(sname) else None

    def images(self, sock: int | None, depth: int = 0) -> list[tuple[int, str, str]]:
        """Image textures feeding a socket, depth-first: (Image ID pointer, output socket, via-node idname)."""
        if sock is None or depth > 10 or sock not in self.links:
            return []
        node, out_name = self.links[sock]
        kind = self.idname(node)
        if kind == "ShaderNodeTexImage":
            img = self.bf.get(node, "bNode", "id", 0)
            return [(img, out_name, "")] if img else []
        if kind == "ShaderNodeBump":
            return []  # a height map, not a normal map
        found = []
        for s in self.nodes[node][1].values():
            for img, o, _ in self.images(s, depth + 1):
                found.append((img, o, kind if out_name else ""))
        if kind.startswith(("ShaderNodeSeparate", "CompositorNodeSep")) and found:
            channel = {"Green": 1, "G": 1, "Blue": 2, "B": 2}.get(out_name, 0)
            found = [(i, f"channel{channel}", kind) for i, _, _ in found]
        return found


def _image(bf: BlendFile, ptr: int, model_dir: Path, cache: dict) -> Texture | None:
    b = bf.block(ptr)
    if b is None:
        return None
    if b.offset in cache:
        return cache[b.offset]
    im = b.offset
    name = bf.id_name(im)
    packed = [bf.get(im, "Image", "packedfile", 0)]
    if bf.has("Image", "packedfiles"):
        packed += [bf.get(p, "ImagePackedFile", "packedfile", 0) for p in bf.listbase(im, "Image", "packedfiles")]
    tex = None
    for pf in packed:
        pb = bf.block(pf, im)
        if pb is None:
            continue
        db = bf.deref(pb.offset, "PackedFile", "data")
        if db is None:
            continue
        try:
            from PIL import Image
            with Image.open(io.BytesIO(bf.data[db.offset:db.offset + db.size])) as img:
                tex = Texture(data=np.asarray(img.convert("RGBA"), np.float32) / 255.0, name=name)
            break
        except (OSError, ValueError) as exc:
            log.warning("packed image %s unreadable: %s", name, exc)
    if tex is None:
        ref = bf.get(im, "Image", "filepath", None) or bf.get(im, "Image", "name", "")
        rel = ref[2:] if ref.startswith("//") else ref
        found = find_texture(rel, model_dir) if rel else None
        tex = Texture(path=found or str(model_dir / rel) if rel else None, name=name)
        if not found:
            log.warning("image %s not found (%s)", name, ref)
    cache[b.offset] = tex
    return tex


def _material(bf: BlendFile, ma: int, model_dir: Path, images: dict) -> Material:
    mat = Material(name=bf.id_name(ma))
    rgb = _linear_to_srgb([bf.get(ma, "Material", c, 0.8) for c in "rgb"])
    mat.base_color = (*rgb, float(bf.get(ma, "Material", "a", 1.0)))
    mat.metallic = float(bf.get(ma, "Material", "metallic", 0.0))
    mat.roughness = float(bf.get(ma, "Material", "roughness", 0.5))
    tree = bf.deref(ma, "Material", "nodetree")
    if tree is None:
        return mat
    g = _Graph(bf, tree.offset)
    outs = [n for n in g.nodes if g.idname(n) == "ShaderNodeOutputMaterial"]
    if not outs:
        return mat
    active = [n for n in outs if bf.get(n, "bNode", "flag", 0) & 2] or outs  # NODE_DO_OUTPUT
    shader = _find_shader(g, g.socket(active[0], "Surface"))
    if shader is None:
        return mat
    kind = g.idname(shader)
    color_sock = g.socket(shader, "Base Color", "Color")
    col = g.default(color_sock)
    if col is not None:
        mat.base_color = (*_linear_to_srgb(np.asarray(col[:3])), mat.base_color[3])
    imgs = g.images(color_sock)
    is_ao = lambda i: any(w in bf.id_name(bf.block(i).offset).lower() for w in AO_WORDS)  # noqa: E731
    base = [i for i in imgs if not is_ao(i[0])]
    ao = [i for i in imgs if is_ao(i[0])]
    if base:
        mat.base_color_tex = _image(bf, base[0][0], model_dir, images)
        mat.base_color = (1.0, 1.0, 1.0, mat.base_color[3])  # glTF semantics: factor multiplies the texture
    if ao:
        mat.occlusion_tex = _image(bf, ao[0][0], model_dir, images)
    if kind == "ShaderNodeEmission":
        mat.emissive_tex, mat.emissive = mat.base_color_tex, tuple(np.asarray(mat.base_color[:3]))
        return mat
    alpha_sock = g.socket(shader, "Alpha")
    alpha_imgs = g.images(alpha_sock)
    a = g.default(alpha_sock)
    if alpha_imgs:
        img, out, _ = alpha_imgs[0]
        if not (base and img == base[0][0] and out == "Alpha"):
            mat.opacity_tex = _image(bf, img, model_dir, images)
        mat.alpha_mode = "MASK"
        mat.alpha_cutoff = float(bf.get(ma, "Material", "alpha_threshold", 0.5))
    elif a is not None and float(a) < 0.999:
        mat.base_color = (*mat.base_color[:3], float(a))
        mat.alpha_mode = "BLEND"
    m = g.default(g.socket(shader, "Metallic"))
    if m is not None:
        mat.metallic = float(m)
    metal = g.images(g.socket(shader, "Metallic"))
    if metal:
        mat.metallic_tex = _image(bf, metal[0][0], model_dir, images)
        mat.metallic_channel = int(metal[0][1][-1]) if metal[0][1].startswith("channel") else 0
        mat.metallic = 1.0
    normal_sock = g.socket(shader, "Normal")
    normals = g.images(normal_sock)
    if normals:
        mat.normal_tex = _image(bf, normals[0][0], model_dir, images)
        nm_node = g.links.get(normal_sock, (None,))[0]
        if nm_node is not None and g.idname(nm_node) == "ShaderNodeNormalMap":
            s = g.default(g.socket(nm_node, "Strength"))
            mat.normal_scale = float(s) if s is not None else 1.0
    em_sock = g.socket(shader, "Emission Color", "Emission")
    strength = g.default(g.socket(shader, "Emission Strength"))
    strength = float(strength) if strength is not None else 1.0
    em_imgs = g.images(em_sock)
    if em_imgs:
        mat.emissive_tex = _image(bf, em_imgs[0][0], model_dir, images)
        mat.emissive = (strength,) * 3
    else:
        ec = g.default(em_sock)
        if ec is not None and strength > 0:
            mat.emissive = tuple(_linear_to_srgb(np.asarray(ec[:3]) * strength))
    return mat


def _find_shader(g: _Graph, sock: int | None, depth: int = 0) -> int | None:
    """The first Principled / Diffuse / Emission / Glossy node feeding a surface socket."""
    if sock is None or sock not in g.links or depth > 6:
        return None
    node = g.links[sock][0]
    if g.idname(node) in ("ShaderNodeBsdfPrincipled", "ShaderNodeBsdfDiffuse", "ShaderNodeEmission",
                          "ShaderNodeBsdfGlossy", "ShaderNodeBsdfToon", "ShaderNodeBackground"):
        return node
    for s in g.nodes[node][1].values():  # Mix/Add shader: take the first shader input
        found = _find_shader(g, s, depth + 1)
        if found is not None:
            return found
    return None


# ------------------------------------------------------------------------------------------- entry

def _visible_objects(bf: BlendFile) -> set[int] | None:
    """Offsets of objects in collections the first scene's first view layer shows (None: no scene data)."""
    scenes = bf.find(b"SC\0\0")
    if not scenes or not bf.has("Scene", "view_layers"):
        return None
    layers = bf.listbase(scenes[0].offset, "Scene", "view_layers")
    if not layers:
        return None
    out: set[int] = set()

    def walk(base: int, struct_name: str, field: str) -> None:
        for lc in bf.listbase(base, struct_name, field):
            col = bf.deref(lc, "LayerCollection", "collection")
            if bf.get(lc, "LayerCollection", "flag", 0) & LAYER_COLLECTION_HIDDEN or col is None \
                    or bf.get(col.offset, "Collection", "flag", 0) & COLLECTION_HIDDEN:
                continue
            for co in bf.listbase(col.offset, "Collection", "gobject"):
                ob = bf.deref(co, "CollectionObject", "ob")
                if ob is not None:
                    out.add(ob.offset)
            walk(lc, "LayerCollection", "layer_collections")

    walk(layers[0], "ViewLayer", "layer_collections")
    return out


def read_blend(path: str | Path) -> Scene:
    """Load the mesh objects of a .blend file. Raises ValueError for unreadable files."""
    path = Path(path)
    try:
        bf = BlendFile(path.read_bytes())
    except (OSError, EOFError) as exc:
        raise ValueError(f"cannot read .blend: {exc}") from exc
    if bf.version < 280:
        raise ValueError(f"Blender {bf.version // 100}.{bf.version % 100} files are not supported (2.80 or newer)")
    scene = Scene(source_path=str(path))
    c4 = np.eye(4)
    c4[:3, :3] = Z_TO_Y
    worlds, images, mats, meshes = {}, {}, {}, {}
    skipped = set()
    visible = _visible_objects(bf)
    for ob_block in bf.find(b"OB\0\0"):
        ob = ob_block.offset
        if bf.get(ob, "Object", "type") != OB_MESH or (visible is not None and ob not in visible):
            continue
        if bf.get(ob, "Object", "restrictflag", 0) & (OB_RESTRICT_VIEWPORT | OB_RESTRICT_RENDER):
            continue
        me_block = bf.block(bf.get(ob, "Object", "data", 0))
        if me_block is None:
            continue
        slots = _slots(bf, ob, me_block.offset, path.parent, mats, images, scene)
        mirrors = []  # (flag, mirror-object frame in object space)
        for md in bf.listbase(ob, "Object", "modifiers"):
            mtype, mode = bf.get(md, "ModifierData", "type"), bf.get(md, "ModifierData", "mode", 1)
            if mtype == MIRROR_TYPE and mode & 3:
                flag = bf.get(md, "MirrorModifierData", "flag", 0)
                if not flag & sum(MOD_MIR_AXIS):
                    flag |= MOD_MIR_AXIS[bf.get(md, "MirrorModifierData", "axis", 0) % 3]  # pre-2.8 field
                mob = bf.block(bf.get(md, "MirrorModifierData", "mirror_ob", 0))
                frame = np.linalg.inv(_world(bf, ob, worlds)) @ _world(bf, mob.offset, worlds) if mob else np.eye(4)
                mirrors.append((flag, frame, float(bf.get(md, "MirrorModifierData", "tolerance", 1e-3))))
            elif mode & 3:
                skipped.add(bf.get(md, "ModifierData", "name", "?"))
        key = (me_block.offset, tuple(slots), tuple((f, fr.round(6).tobytes(), t) for f, fr, t in mirrors))
        if key not in meshes:
            mesh, face_slots = _build_mesh(bf.id_name(me_block.offset), bf, me_block.offset)
            if mesh is None:
                continue
            for flag, frame, tol in mirrors:
                mesh, face_slots = _mirror(mesh, face_slots, flag, frame, tol)
            mesh.positions = (mesh.positions.astype(np.float64) @ Z_TO_Y.T).astype(np.float32)
            mesh.normals = (mesh.normals.astype(np.float64) @ Z_TO_Y.T).astype(np.float32)
            slot_arr = np.asarray(slots, np.int32)
            mesh.face_materials = slot_arr[np.clip(face_slots, 0, len(slot_arr) - 1)]
            meshes[key] = len(scene.meshes)
            scene.meshes.append(mesh)
        w = c4 @ _world(bf, ob, worlds) @ c4.T
        t, r, s = mathutil.decompose(w)
        scene.nodes.append(Node(bf.id_name(ob), translation=t, rotation=r, scale=s, mesh=meshes[key]))
    if skipped:
        log.info("modifiers not applied (static import): %s", ", ".join(sorted(skipped)))
    if not scene.meshes:
        raise ValueError("no mesh objects in .blend file")
    log.info("read %s (Blender %d): %s", path.name, bf.version, scene.summary())
    return scene


def _slots(bf, ob, me, model_dir, mats, images, scene) -> list[int]:
    """Scene material index per material slot (object-linked slots override mesh slots)."""
    n = max(bf.get(ob, "Object", "totcol", 0), bf.get(me, "Mesh", "totcol", 0))
    ptr_t = np.uint64 if bf.ptr == 8 else np.uint32
    me_mats = bf.array(bf.get(me, "Mesh", "mat", 0), ptr_t, 1, me) if n else None
    ob_mats = bf.array(bf.get(ob, "Object", "mat", 0), ptr_t, 1, ob) if n else None
    bits = bf.array(bf.get(ob, "Object", "matbits", 0), np.uint8, 1, ob) if n else None
    out = []
    for k in range(n):
        use_ob = bits is not None and k < len(bits) and bits[k] and ob_mats is not None and k < len(ob_mats)
        ptr = int(ob_mats[k]) if use_ob else (int(me_mats[k]) if me_mats is not None and k < len(me_mats) else 0)
        b = bf.block(ptr)
        if b is None:
            out.append(_default(mats, scene))
            continue
        if b.offset not in mats:
            mats[b.offset] = len(scene.materials)
            scene.materials.append(_material(bf, b.offset, model_dir, images))
        out.append(mats[b.offset])
    return out or [_default(mats, scene)]


def _default(mats: dict, scene: Scene) -> int:
    if "default" not in mats:
        mats["default"] = len(scene.materials)
        scene.materials.append(Material(name="default"))
    return mats["default"]
