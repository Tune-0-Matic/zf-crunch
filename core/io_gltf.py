"""glTF 2.0 / GLB reader and writer (pygltflib), including skins and animation."""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import numpy as np
import pygltflib as g
from PIL import Image

from . import mathutil
from .image_out import save_png
from .scene import AnimationClip, Channel, Material, Mesh, Node, Scene, Skin, Texture
from .textures import find_texture

log = logging.getLogger(__name__)

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_NORM_DIV = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}
NEAREST, LINEAR = 9728, 9729


# ----------------------------------------------------------------------------------------------- reading

class _Reader:
    def __init__(self, path: Path):
        self.path = path
        self.gltf = g.GLTF2().load(str(path))
        self._buffers: dict[int, bytes] = {}

    def buffer(self, i: int) -> bytes:
        if i not in self._buffers:
            b = self.gltf.buffers[i]
            if b.uri is None:
                self._buffers[i] = self.gltf.binary_blob() or b""
            elif b.uri.startswith("data:"):
                self._buffers[i] = base64.b64decode(b.uri.split(",", 1)[1])
            else:
                self._buffers[i] = (self.path.parent / b.uri).read_bytes()
        return self._buffers[i]

    def view_bytes(self, vi: int) -> bytes:
        bv = self.gltf.bufferViews[vi]
        data = self.buffer(bv.buffer)
        off = bv.byteOffset or 0
        return data[off:off + bv.byteLength]

    def accessor(self, ai: int) -> np.ndarray:
        """Decode an accessor to a float/int numpy array of shape (count, components)."""
        a = self.gltf.accessors[ai]
        dt = np.dtype(_CT[a.componentType])
        nc = _NC[a.type]
        if a.bufferView is not None:
            bv = self.gltf.bufferViews[a.bufferView]
            raw = self.view_bytes(a.bufferView)
            stride = bv.byteStride or dt.itemsize * nc
            off = a.byteOffset or 0
            if stride == dt.itemsize * nc:
                out = np.frombuffer(raw, dt, a.count * nc, off).reshape(a.count, nc)
            else:
                rows = np.frombuffer(raw, np.uint8, stride * (a.count - 1) + dt.itemsize * nc, off)
                out = np.lib.stride_tricks.as_strided(rows, (a.count, dt.itemsize * nc), (stride, 1))
                out = np.ascontiguousarray(out).view(dt).reshape(a.count, nc)
            out = out.copy()
        else:
            out = np.zeros((a.count, nc), dt)
        if a.sparse is not None:
            sp = a.sparse
            idx = np.frombuffer(self.view_bytes(sp.indices.bufferView), _CT[sp.indices.componentType], sp.count,
                                sp.indices.byteOffset or 0)
            val = np.frombuffer(self.view_bytes(sp.values.bufferView), dt, sp.count * nc,
                                sp.values.byteOffset or 0).reshape(sp.count, nc)
            out[idx.astype(np.int64)] = val
        if a.normalized and dt.type in _NORM_DIV:
            out = np.maximum(out.astype(np.float32) / _NORM_DIV[dt.type], -1.0)
        return out

    def texture(self, info, cache: dict) -> Texture | None:
        if info is None or info.index is None or info.index >= len(self.gltf.textures):
            return None
        if getattr(info, "texCoord", 0):
            log.warning("texture uses TEXCOORD_%d; ZF Crunch samples TEXCOORD_0", info.texCoord)
        src = self.gltf.textures[info.index].source
        if src is None:
            return None
        if src in cache:
            return cache[src]
        im = self.gltf.images[src]
        tex = Texture(name=im.name or im.uri or f"image{src}")
        try:
            if im.bufferView is not None:
                tex.data = _decode(self.view_bytes(im.bufferView))
            elif im.uri and im.uri.startswith("data:"):
                tex.data = _decode(base64.b64decode(im.uri.split(",", 1)[1]))
            elif im.uri:
                from urllib.parse import unquote
                tex.path = find_texture(unquote(im.uri), self.path.parent) or str(self.path.parent / unquote(im.uri))
        except (OSError, ValueError) as exc:
            log.warning("cannot decode image %s: %s", tex.name, exc)
        cache[src] = tex
        return tex


def _decode(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGBA"), np.float32) / 255.0


def _material(r: _Reader, m, cache: dict) -> Material:
    out = Material(name=m.name or "material")
    pbr = m.pbrMetallicRoughness
    if pbr is not None:
        out.base_color = tuple(pbr.baseColorFactor or (1, 1, 1, 1))
        out.base_color_tex = r.texture(pbr.baseColorTexture, cache)
        out.metallic = 1.0 if pbr.metallicFactor is None else float(pbr.metallicFactor)
        out.roughness = 1.0 if pbr.roughnessFactor is None else float(pbr.roughnessFactor)
        out.metallic_tex = r.texture(pbr.metallicRoughnessTexture, cache)
    if m.normalTexture is not None:
        out.normal_tex = r.texture(m.normalTexture, cache)
        out.normal_scale = float(m.normalTexture.scale if m.normalTexture.scale is not None else 1.0)
    out.occlusion_tex = r.texture(m.occlusionTexture, cache)
    out.emissive = tuple(m.emissiveFactor or (0, 0, 0))
    strength = ((m.extensions or {}).get("KHR_materials_emissive_strength") or {}).get("emissiveStrength")
    if strength:
        out.emissive = tuple(float(c) * strength for c in out.emissive)
    out.emissive_tex = r.texture(m.emissiveTexture, cache)
    out.alpha_mode = m.alphaMode or "OPAQUE"
    out.alpha_cutoff = 0.5 if m.alphaCutoff is None else float(m.alphaCutoff)
    out.double_sided = bool(m.doubleSided)
    return out


def _triangles(mode: int | None, idx: np.ndarray) -> np.ndarray:
    mode = 4 if mode is None else mode
    if mode == 4:
        return idx.reshape(-1, 3)
    if mode == 5:  # strip
        t = np.stack([idx[:-2], idx[1:-1], idx[2:]], 1)
        t[1::2] = t[1::2][:, [1, 0, 2]]
        return t
    if mode == 6:  # fan
        return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], 1)
    return np.zeros((0, 3), np.int64)  # points/lines carry no surface


def _mesh(r: _Reader, gm, mat_base: int) -> Mesh | None:
    parts = []
    for p in gm.primitives:
        at = p.attributes
        if at.POSITION is None or (p.mode not in (None, 4, 5, 6)):
            continue
        pos = r.accessor(at.POSITION).astype(np.float32)
        idx = r.accessor(p.indices).reshape(-1).astype(np.int64) if p.indices is not None else np.arange(len(pos))
        parts.append(dict(
            pos=pos, tris=_triangles(p.mode, idx),
            nrm=r.accessor(at.NORMAL).astype(np.float32) if at.NORMAL is not None else None,
            uv0=r.accessor(at.TEXCOORD_0).astype(np.float32) if at.TEXCOORD_0 is not None else None,
            uv1=r.accessor(at.TEXCOORD_1).astype(np.float32) if at.TEXCOORD_1 is not None else None,
            col=r.accessor(at.COLOR_0).astype(np.float32) if at.COLOR_0 is not None else None,
            j=r.accessor(at.JOINTS_0).astype(np.int32) if at.JOINTS_0 is not None else None,
            w=r.accessor(at.WEIGHTS_0).astype(np.float32) if at.WEIGHTS_0 is not None else None,
            mat=(p.material if p.material is not None else -1)))
    if not parts:
        return None
    n = [len(p["pos"]) for p in parts]
    off = np.cumsum([0] + n[:-1])

    def cat(key, width, fill):
        if all(p[key] is None for p in parts):
            return None
        rows = []
        for p, k in zip(parts, n):
            a = p[key]
            if a is None:
                a = np.tile(np.asarray(fill, np.float32), (k, 1))
            elif a.shape[1] < width:  # COLOR_0 may be RGB
                a = np.concatenate([a, np.ones((k, width - a.shape[1]), a.dtype)], 1)
            rows.append(a)
        return np.concatenate(rows)

    mats = np.concatenate([np.full(len(p["tris"]), p["mat"]) for p in parts])
    uvs = [u for u in (cat("uv0", 2, (0, 0)), cat("uv1", 2, (0, 0))) if u is not None]
    nrm = cat("nrm", 3, (0, 0, 1))
    mesh = Mesh(name=gm.name or "mesh", positions=np.concatenate([p["pos"] for p in parts]),
                indices=np.concatenate([p["tris"] + o for p, o in zip(parts, off)]),
                normals=nrm if all(p["nrm"] is not None for p in parts) else None,
                uvs=uvs, colors=cat("col", 4, (1, 1, 1, 1)),
                face_materials=np.where(mats < 0, mat_base, mats).astype(np.int32),
                joints=cat("j", 4, (0, 0, 0, 0)), weights=cat("w", 4, (0, 0, 0, 0)))
    return mesh


def read_gltf(path: str | Path) -> Scene:
    """Read .gltf or .glb into the internal scene."""
    path = Path(path)
    r = _Reader(path)
    gl = r.gltf
    scene = Scene(source_path=str(path))
    cache: dict = {}
    scene.materials = [_material(r, m, cache) for m in gl.materials]
    default_mat = len(scene.materials)
    scene.materials.append(Material(name="default"))
    mesh_map = {}
    for i, gm in enumerate(gl.meshes):
        m = _mesh(r, gm, default_mat)
        if m is not None:
            mesh_map[i] = len(scene.meshes)
            scene.meshes.append(m)
    parent = {c: i for i, n in enumerate(gl.nodes) for c in (n.children or [])}
    for i, n in enumerate(gl.nodes):
        node = Node(name=n.name or f"node{i}", parent=parent.get(i, -1))
        if n.matrix is not None:
            node.translation, node.rotation, node.scale = mathutil.decompose(np.array(n.matrix).reshape(4, 4).T)
        else:
            node.translation = np.array(n.translation or [0, 0, 0], float)
            node.rotation = np.array(n.rotation or [0, 0, 0, 1], float)
            node.scale = np.array(n.scale or [1, 1, 1], float)
        node.mesh = mesh_map.get(n.mesh) if n.mesh is not None else None
        node.skin = n.skin
        scene.nodes.append(node)
    _instance_meshes(scene)
    for s in gl.skins:
        ibm = (r.accessor(s.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
               if s.inverseBindMatrices is not None else np.stack([np.eye(4)] * len(s.joints)))
        scene.skins.append(Skin(joints=list(s.joints), inverse_bind=ibm, name=s.name or "skin"))
    for ai, a in enumerate(gl.animations):
        clip = AnimationClip(name=a.name or f"clip{ai}")
        for ch in a.channels:
            if ch.target.node is None or ch.target.path not in ("translation", "rotation", "scale"):
                continue
            smp = a.samplers[ch.sampler]
            t = r.accessor(smp.input).reshape(-1).astype(np.float64)
            v = r.accessor(smp.output).astype(np.float64)
            interp = smp.interpolation or "LINEAR"
            if interp == "CUBICSPLINE":  # keep the values, drop the tangents
                v = v.reshape(len(t), 3, -1)[:, 1]
                interp = "LINEAR"
            clip.channels.append(Channel(ch.target.node, ch.target.path, t, v.reshape(len(t), -1), interp))
        if clip.channels:
            scene.clips.append(clip)
    if not any(i == default_mat for m in scene.meshes for i in np.unique(m.face_materials)):
        scene.materials.pop()
    log.info("read glTF %s: %d pieces, %d triangles, %d bones, %d clips", path.name, len(scene.mesh_nodes()),
             scene.triangle_count, scene.joint_count(), len(scene.clips))
    return scene


def _instance_meshes(scene: Scene) -> None:
    """glTF lets several nodes share one mesh; pieces need their own copy."""
    seen = set()
    for n in scene.nodes:
        if n.mesh is None:
            continue
        if n.mesh in seen:
            import copy
            scene.meshes.append(copy.deepcopy(scene.meshes[n.mesh]))
            n.mesh = len(scene.meshes) - 1
        seen.add(n.mesh)


# ----------------------------------------------------------------------------------------------- writing

class _Builder:
    def __init__(self):
        self.gltf = g.GLTF2(asset=g.Asset(version="2.0", generator="ZF Crunch"))
        self.blob = bytearray()

    def view(self, data: bytes, target: int | None = None) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        self.gltf.bufferViews.append(g.BufferView(buffer=0, byteOffset=len(self.blob), byteLength=len(data),
                                                  target=target))
        self.blob += data
        return len(self.gltf.bufferViews) - 1

    def accessor(self, arr: np.ndarray, kind: str, ctype: int, target: int | None = None,
                 minmax: bool = False, normalized: bool = False) -> int:
        arr = np.ascontiguousarray(arr, _CT[ctype])
        v = self.view(arr.tobytes(), target)
        acc = g.Accessor(bufferView=v, componentType=ctype, count=len(arr), type=kind, normalized=normalized or None)
        if minmax:
            flat = arr.reshape(len(arr), -1)
            acc.min = flat.min(0).astype(float).tolist()
            acc.max = flat.max(0).astype(float).tolist()
        self.gltf.accessors.append(acc)
        return len(self.gltf.accessors) - 1


def _png_bytes(tex: Texture, indexed_palette: np.ndarray | None) -> bytes:
    if tex.data is None and tex.path and Path(tex.path).suffix.lower() == ".png" and indexed_palette is None:
        return Path(tex.path).read_bytes()
    data = tex.load()
    if data is None:
        raise ValueError(f"texture {tex.name or tex.path} cannot be read")
    buf = io.BytesIO()
    save_png(Texture(data=data), buf, indexed=indexed_palette is not None, palette=indexed_palette)
    return buf.getvalue()


def write_gltf(scene: Scene, path: str | Path, filtering: str = "nearest",
               indexed_palette: np.ndarray | None = None) -> list[str]:
    """Write .glb (embedded) or .gltf (+ .bin + .png). indexed_palette: (K, 3) uint8 to write the base
    colour textures as indexed PNGs. Returns warnings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    glb = path.suffix.lower() == ".glb"
    b = _Builder()
    gl = b.gltf
    flt = NEAREST if filtering == "nearest" else LINEAR
    gl.samplers.append(g.Sampler(magFilter=flt, minFilter=flt, wrapS=10497, wrapT=10497))
    tex_index: dict[int, int] = {}

    def texture(tex: Texture | None, indexed: bool = False) -> int | None:
        if tex is None or (tex.data is None and tex.missing):
            return None
        if id(tex) not in tex_index:
            data = _png_bytes(tex, indexed_palette if indexed else None)
            if glb:
                gl.images.append(g.Image(bufferView=b.view(data), mimeType="image/png", name=tex.name or None))
            else:
                name = f"{path.stem}_{len(gl.images)}.png"
                (path.parent / name).write_bytes(data)
                gl.images.append(g.Image(uri=name, name=tex.name or None))
            gl.textures.append(g.Texture(sampler=0, source=len(gl.images) - 1))
            tex_index[id(tex)] = len(gl.textures) - 1
        return tex_index[id(tex)]

    for m in scene.materials:
        pbr = g.PbrMetallicRoughness(baseColorFactor=list(map(float, m.base_color)), metallicFactor=float(m.metallic),
                                     roughnessFactor=float(m.roughness))
        bt = texture(m.base_color_tex, indexed=True)
        if bt is not None:
            pbr.baseColorTexture = g.TextureInfo(index=bt)
        mt = texture(m.metallic_tex) if m.metallic_channel == 2 else None
        if mt is not None:
            pbr.metallicRoughnessTexture = g.TextureInfo(index=mt)
        gm = g.Material(name=m.name, pbrMetallicRoughness=pbr, alphaMode=m.alpha_mode, doubleSided=m.double_sided,
                        emissiveFactor=list(map(float, m.emissive)) if any(m.emissive) else None)
        if m.alpha_mode == "MASK":
            gm.alphaCutoff = float(m.alpha_cutoff)
        nt = texture(m.normal_tex)
        if nt is not None:
            gm.normalTexture = g.NormalMaterialTexture(index=nt, scale=float(m.normal_scale))
        ot = texture(m.occlusion_tex) if m.occlusion_channel == 0 else None
        if ot is not None:
            gm.occlusionTexture = g.OcclusionTextureInfo(index=ot)
        et = texture(m.emissive_tex)
        if et is not None:
            gm.emissiveTexture = g.TextureInfo(index=et)
        gl.materials.append(gm)

    mesh_index = {}
    for mi, mesh in enumerate(scene.meshes):
        if not any(n.mesh == mi for n in scene.nodes):
            continue
        attrs = g.Attributes(POSITION=b.accessor(mesh.positions, "VEC3", 5126, 34962, minmax=True),
                             NORMAL=b.accessor(mesh.ensure_normals(), "VEC3", 5126, 34962))
        for k, uv in enumerate(mesh.uvs[:2]):
            setattr(attrs, f"TEXCOORD_{k}", b.accessor(uv, "VEC2", 5126, 34962))
        if mesh.colors is not None:
            attrs.COLOR_0 = b.accessor(mesh.colors, "VEC4", 5126, 34962)
        if mesh.joints is not None:
            attrs.JOINTS_0 = b.accessor(mesh.joints, "VEC4", 5123, 34962)
            attrs.WEIGHTS_0 = b.accessor(mesh.weights, "VEC4", 5126, 34962)
        prims = []
        big = len(mesh.positions) > 65535
        for mat in np.unique(mesh.face_materials):
            tris = mesh.indices[mesh.face_materials == mat]
            ia = b.accessor(tris.reshape(-1), "SCALAR", 5125 if big else 5123, 34963)
            prims.append(g.Primitive(attributes=attrs, indices=ia, material=int(mat) if mat < len(gl.materials) else None))
        gl.meshes.append(g.Mesh(name=mesh.name, primitives=prims))
        mesh_index[mi] = len(gl.meshes) - 1

    for i, n in enumerate(scene.nodes):
        gn = g.Node(name=n.name)
        t, r, s = np.asarray(n.translation, float), np.asarray(n.rotation, float), np.asarray(n.scale, float)
        if not np.allclose(t, 0):
            gn.translation = t.tolist()
        if not np.allclose(r, [0, 0, 0, 1]):
            gn.rotation = (r / np.linalg.norm(r)).tolist()
        if not np.allclose(s, 1):
            gn.scale = s.tolist()
        if n.mesh is not None and n.mesh in mesh_index:
            gn.mesh = mesh_index[n.mesh]
            if n.skin is not None:
                gn.skin = n.skin
        children = [c for c, cn in enumerate(scene.nodes) if cn.parent == i]
        if children:
            gn.children = children
        gl.nodes.append(gn)
    gl.scenes.append(g.Scene(nodes=[i for i, n in enumerate(scene.nodes) if n.parent < 0]))
    gl.scene = 0

    for s in scene.skins:
        ibm = b.accessor(np.asarray(s.inverse_bind).transpose(0, 2, 1).reshape(-1, 16), "MAT4", 5126)
        gl.skins.append(g.Skin(name=s.name, joints=[int(j) for j in s.joints], inverseBindMatrices=ibm))

    for clip in scene.clips:
        ga = g.Animation(name=clip.name)
        for ch in clip.channels:
            inp = b.accessor(np.asarray(ch.times, np.float32).reshape(-1, 1), "SCALAR", 5126, minmax=True)
            kind = "VEC4" if ch.path == "rotation" else "VEC3"
            out = b.accessor(np.asarray(ch.values, np.float32), kind, 5126)
            ga.samplers.append(g.AnimationSampler(input=inp, output=out, interpolation=ch.interpolation))
            ga.channels.append(g.AnimationChannel(sampler=len(ga.samplers) - 1,
                                                  target=g.AnimationChannelTarget(node=ch.node, path=ch.path)))
        gl.animations.append(ga)

    gl.buffers.append(g.Buffer(byteLength=len(b.blob)))
    if glb:
        gl.set_binary_blob(bytes(b.blob))
        gl.save_binary(str(path))
    else:
        bin_name = path.with_suffix(".bin").name
        (path.parent / bin_name).write_bytes(bytes(b.blob))
        gl.buffers[0].uri = bin_name
        gl.save_json(str(path))
    return []
