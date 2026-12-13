"""The converter: scene in → reduced, atlased, baked, palettised scene out. No UI imports."""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import colour, dither, mathutil
from .atlas import build_atlas
from .bake import bake
from .decimate import decimate, recommended_min_tris, split_budget
from .pieces import LowPiece, SourcePiece
from .raycast import Tracer, sphere_directions
from .scene import Material, Mesh, Scene, Texture
from .settings import Settings
from .weld import crease_normals, weld

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]


@dataclass
class ConvertResult:
    scene: Scene
    texture: Texture  # final RGBA atlas
    palette: np.ndarray  # (K, 3) 0..1
    stats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def gather(scene: Scene, st: Settings) -> list[SourcePiece]:
    """Flatten every live mesh node into a world-space SourcePiece, applying merges."""
    world = scene.world_matrices()
    deleted = set(int(i) for i in st.deleted_pieces)
    pieces: dict[int, SourcePiece] = {}
    for ni in scene.mesh_nodes():
        if ni in deleted:
            continue
        node, mesh = scene.nodes[ni], scene.meshes[scene.nodes[ni].mesh]
        skinned = node.skin is not None and mesh.joints is not None
        m = np.eye(4) if skinned else world[ni]
        pos = mathutil.transform_points(m, mesh.positions)
        nrm = mathutil.transform_normals(m, mesh.ensure_normals())
        faces = mesh.indices[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else mesh.indices
        pieces[ni] = SourcePiece(
            node=ni, name=node.name, positions=pos, faces=faces.astype(np.int64), normals=nrm,
            uvs=mesh.uvs[0] if mesh.uvs else None, colors=mesh.colors, face_mats=mesh.face_materials.astype(np.int64),
            joints=mesh.joints if skinned else None, weights=mesh.weights if skinned else None,
            skin=node.skin if skinned else None)
    for group in st.merge_groups:
        live = [int(i) for i in group if int(i) in pieces]
        if len(live) > 1:
            pieces[live[0]] = merge_pieces([pieces.pop(i) if k else pieces[i] for k, i in enumerate(live)])
    return [pieces[k] for k in sorted(pieces)]


def merge_pieces(parts: list[SourcePiece]) -> SourcePiece:
    """Concatenate pieces into the first one. Optional arrays are filled with defaults where missing."""
    off = np.cumsum([0] + [len(p.positions) for p in parts[:-1]])
    n = [len(p.positions) for p in parts]

    def cat(attr, default):
        if all(getattr(p, attr) is None for p in parts):
            return None
        return np.concatenate([getattr(p, attr) if getattr(p, attr) is not None else default(k) for k, p in enumerate(parts)])

    skinned = [p for p in parts if p.joints is not None]
    if skinned and len(skinned) != len(parts):
        raise ValueError("cannot merge rigged and static pieces")
    return SourcePiece(
        node=parts[0].node, name=parts[0].name,
        positions=np.concatenate([p.positions for p in parts]),
        faces=np.concatenate([p.faces + o for p, o in zip(parts, off)]),
        normals=np.concatenate([p.normals for p in parts]),
        uvs=cat("uvs", lambda k: np.zeros((n[k], 2), np.float32)),
        colors=cat("colors", lambda k: np.ones((n[k], 4), np.float32)),
        face_mats=np.concatenate([p.face_mats for p in parts]),
        joints=cat("joints", lambda k: np.zeros((n[k], 4), np.int32)),
        weights=cat("weights", lambda k: np.zeros((n[k], 4), np.float32)),
        skin=parts[0].skin)


def remove_hidden_faces(sources: list[SourcePiece], directions: int = 48) -> int:
    """Delete faces that no ray from outside can reach: for each face, rays leave its centroid over the
    whole sphere; a face is visible if any ray escapes without hitting the model. Returns faces removed."""
    allp = np.concatenate([s.positions for s in sources])
    offs = np.cumsum([0] + [len(s.positions) for s in sources[:-1]])
    tracer = Tracer(allp, np.concatenate([s.faces + o for s, o in zip(sources, offs)]))
    diag = float(np.linalg.norm(np.ptp(allp, axis=0)))
    dirs = sphere_directions(directions)
    removed = 0
    for s in sources:
        p = s.positions[s.faces].astype(np.float64)
        c = p.mean(1)
        fn = mathutil.face_normals(s.positions, s.faces).astype(np.float64)
        visible = np.zeros(len(c), bool)
        for side in (1.0, -1.0):  # either side may face outwards (open or flipped geometry)
            o = c + side * fn * diag * 1e-4
            todo = np.nonzero(~visible)[0]
            for d in dirs:
                if len(todo) == 0:
                    break
                facing = np.sum(fn[todo] * d, 1) * side > 0
                cand = todo[facing]
                if len(cand) == 0:
                    continue
                esc = ~tracer.occluded(o[cand], np.broadcast_to(d, (len(cand), 3)), diag * 4)
                visible[cand[esc]] = True
                todo = np.nonzero(~visible)[0]
        removed += int((~visible).sum())
        s.faces = s.faces[visible]
        s.face_mats = s.face_mats[visible]
    return removed


def target_total(src_tris: int, st: Settings) -> int:
    if st.target_mode == "percent":
        return max(4, int(round(src_tris * st.keep_percent / 100.0)))
    return max(4, int(st.target_tris))


def reduce(sources: list[SourcePiece], st: Settings) -> list[np.ndarray]:
    """Decimated faces per source piece (indexing that piece's source vertices)."""
    counts = [len(s.faces) for s in sources]
    total = target_total(sum(counts), st)
    preserve = st.uv_mode == "preserve"
    if st.reduce_mode == "pieces" or len(sources) == 1:
        ov = {i: st.override(s.node).tris for i, s in enumerate(sources) if st.override(s.node).tris}
        budget = split_budget(counts, total, ov)
        return [decimate(s.positions, s.faces, t, uvs=s.uvs if preserve else None) for s, t in zip(sources, budget)]
    # whole model: one collapse over all pieces; pieces never share vertices so faces split back cleanly
    offs = np.cumsum([0] + [len(s.positions) for s in sources])
    pos = np.concatenate([s.positions for s in sources])
    faces = np.concatenate([s.faces + o for s, o in zip(sources, offs[:-1])])
    group = np.repeat(np.arange(len(sources)), np.diff(offs))
    uvs = None
    if preserve:
        uvs = np.concatenate([s.uvs if s.uvs is not None else np.zeros((len(s.positions), 2)) for s in sources])
    out = decimate(pos, faces, total, uvs=uvs, group=group)
    owner = group[out[:, 0]]
    return [out[owner == i] - offs[i] for i in range(len(sources))]


def build_low(sources: list[SourcePiece], reduced: list[np.ndarray], st: Settings):
    """Atlas the reduced pieces. Returns (LowPieces, Atlas)."""
    meshes, used_lists = [], []
    for s, f in zip(sources, reduced):
        used, compact = np.unique(f, return_inverse=True)
        used_lists.append(used)
        uv = s.uvs[used] if (st.uv_mode == "preserve" and s.uvs is not None) else None
        meshes.append((s.positions[used], compact.reshape(-1, 3), uv))
    importance = [float(np.clip(st.override(s.node).importance, 0.25, 4.0)) for s in sources]
    existing = st.uv_mode == "preserve" and all(m[2] is not None for m in meshes)
    atlas = build_atlas(meshes, importance, seed=st.uv_seed, tex_size=st.tex_size,
                        texels_per_unit=st.texels_per_unit if st.pixel_size_mode else None,
                        padding=st.padding, existing_uvs=existing)
    lows = []
    for s, used, ap in zip(sources, used_lists, atlas.pieces):
        src_v = used[ap.xref]
        pos = s.positions[src_v]
        # smooth normals over welded positions: stable ray directions for the bake
        weld_id = np.unique(np.rint(pos / max(s.diag * 1e-6, 1e-12)).astype(np.int64), axis=0,
                            return_inverse=True)[1].reshape(-1)
        acc = np.zeros((weld_id.max() + 1 if len(weld_id) else 0, 3))
        fa = mathutil.face_normals(pos, ap.faces, normalize=False)
        for k in range(3):
            np.add.at(acc, weld_id[ap.faces[:, k]], fa)
        nrm = acc[weld_id]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
        lows.append(LowPiece(positions=pos, faces=ap.faces, normals=nrm.astype(np.float32), uvs=ap.uvs,
                             src_vertex=src_v, weld_id=weld_id))
    return lows, atlas


def colourise(img: np.ndarray, filled: np.ndarray, st: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Adjust, cut alpha, build/apply the palette with dithering. Returns (RGBA image, palette)."""
    rgb = colour.adjust(img[..., :3], st.brightness, st.contrast, st.saturation)
    alpha = img[..., 3]
    has_alpha = bool((alpha[filled] < st.alpha_cutoff).any()) if filled.any() else False
    solid = alpha >= st.alpha_cutoff if has_alpha else np.ones(alpha.shape, bool)
    use = filled & solid
    if st.palette:
        pal = colour.finish_palette(np.array([hex_to_rgb(c) for c in st.palette]), st.rgb555, st.rgb555_raw)
    else:
        pal = colour.make_palette(rgb[use] if use.any() else rgb.reshape(-1, 3), st.colors, st.quantizer, st.rgb555,
                                   st.rgb555_raw)
    idx = dither.apply(rgb, use, pal, st.dither_pattern, st.dither_strength)
    out = np.concatenate([pal[idx], solid[..., None].astype(np.float64)], axis=2).astype(np.float32)
    return out, pal


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def build_output(scene: Scene, sources: list[SourcePiece], lows: list[LowPiece], tex: Texture, alpha: bool) -> Scene:
    """New scene: same nodes/skins/clips, one atlas material, reduced meshes in node-local space."""
    out = Scene(nodes=[copy.copy(n) for n in scene.nodes], skins=scene.skins, clips=scene.clips,
                source_path=scene.source_path)
    out.materials = [Material(name="zf_atlas", base_color_tex=tex, alpha_mode="MASK" if alpha else "OPAQUE",
                              alpha_cutoff=0.5, double_sided=alpha)]
    for n in out.nodes:
        n.mesh = None
    world = scene.world_matrices()
    for s, low in zip(sources, lows):
        corner = low.faces.ravel()
        cn = crease_normals(low.positions, low.faces, low.weld_id)
        corners = {"positions": low.positions[corner], "normals": cn, "uv": low.uvs[corner],
                   "src": low.src_vertex[corner][:, None]}
        tol = {"positions": max(s.diag, 1e-9) * 1e-7, "normals": 1e-4, "uv": 1e-7}
        if s.joints is not None:
            tol["src"] = 1  # different source vertices may carry different weights
        verts, faces = weld(corners, tol)
        pos, nrm = verts["positions"], verts["normals"]
        if s.skin is None:  # back into the node's local space (keeps rigid attachments to bones)
            inv = np.linalg.inv(world[s.node])
            pos = mathutil.transform_points(inv, pos)
            nrm = mathutil.transform_normals(inv, nrm)
            if np.linalg.det(inv[:3, :3]) < 0:
                faces = faces[:, ::-1]
        mesh = Mesh(name=s.name, positions=pos, indices=faces, normals=nrm, uvs=[verts["uv"]])
        if s.joints is not None:
            mesh.joints, mesh.weights = normalize_weights(s.joints[verts["src"][:, 0]], s.weights[verts["src"][:, 0]])
        out.meshes.append(mesh)
        out.nodes[s.node].mesh = len(out.meshes) - 1
    return out


def normalize_weights(joints: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the 4 largest influences and make them sum to 1."""
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    j = np.take_along_axis(joints, order, 1).astype(np.int32)
    w = np.take_along_axis(weights, order, 1).astype(np.float64)
    s = w.sum(1, keepdims=True)
    w = np.where(s > 0, w / np.where(s > 0, s, 1), np.array([1.0, 0, 0, 0]))
    return j, w.astype(np.float32)


def convert(scene: Scene, st: Settings, progress: Progress | None = None) -> ConvertResult:
    """Run the whole pipeline. Raises ValueError for unusable input."""
    say = progress or (lambda msg, frac: None)
    t0 = time.perf_counter()
    times = {}
    warnings: list[str] = []
    sources = gather(scene, st)
    if not sources or sum(len(s.faces) for s in sources) == 0:
        raise ValueError("the model has no triangles to convert")
    src_tris = sum(len(s.faces) for s in sources)
    rigged = any(s.joints is not None for s in sources)
    transparent = any(m.transparent for m in scene.materials)
    if st.remove_hidden:
        if rigged or transparent:
            warnings.append("Remove hidden faces was skipped: it is disabled for "
                            + ("rigged models." if rigged else "transparent materials."))
        else:
            say("Removing hidden faces", 0.05)
            n = remove_hidden_faces(sources)
            log.info("removed %d hidden faces", n)
    times["gather"] = time.perf_counter() - t0
    say("Reducing geometry", 0.15)
    t = time.perf_counter()
    reduced = reduce(sources, st)
    times["decimate"] = time.perf_counter() - t
    gone = [s.name for s, f in zip(sources, reduced) if len(f) == 0]
    if gone:
        warnings.append(f"{len(gone)} small piece(s) were reduced away ({', '.join(gone[:5])}"
                        f"{', ...' if len(gone) > 5 else ''}). Use Pieces mode to keep them.")
        keep = [i for i, f in enumerate(reduced) if len(f)]
        sources, reduced = [sources[i] for i in keep], [reduced[i] for i in keep]
    out_tris = sum(len(f) for f in reduced)
    target = target_total(src_tris, st)
    shortfall = st.uv_mode == "preserve" and out_tris > target * 1.1
    if shortfall:
        warnings.insert(0, f"Preserve original UVs stopped at {out_tris} triangles (target {target}): UV seams "
                           "can't be collapsed. Turn off Preserve original UVs to reach the target.")
    if rigged:
        rec = recommended_min_tris(scene.joint_count(), sum(len(s.positions) for s in sources))
        if out_tris < rec:
            warnings.append(f"{out_tris} triangles is below the recommended minimum of {rec} for "
                            f"{scene.joint_count()} bones: joints may not bend cleanly.")
    say("Packing UV atlas", 0.35)
    t = time.perf_counter()
    lows, atlas = build_low(sources, reduced, st)
    times["atlas"] = time.perf_counter() - t
    say("Baking texture", 0.55)
    t = time.perf_counter()
    img, filled = bake(sources, lows, scene.materials, atlas.width, atlas.height, st)
    times["bake"] = time.perf_counter() - t
    say("Reducing colours", 0.85)
    t = time.perf_counter()
    rgba, pal = colourise(img, filled, st)
    times["colour"] = time.perf_counter() - t
    has_alpha = bool((rgba[..., 3] < 1).any())
    tex = Texture(data=rgba, name="zf_atlas")
    out = build_output(scene, sources, lows, tex, has_alpha)
    times["total"] = time.perf_counter() - t0
    stats = {"source_triangles": src_tris, "triangles": out.triangle_count, "atlas_width": atlas.width,
             "atlas_height": atlas.height, "atlas_utilization": atlas.utilization, "colors": int(len(pal)),
             "vertices": sum(m.positions.shape[0] for m in out.meshes), "times": times,
             "target_triangles": target, "uv_preserve_shortfall": shortfall}
    say("Done", 1.0)
    log.info("converted %d → %d triangles in %.2fs", src_tris, out.triangle_count, times["total"])
    return ConvertResult(scene=out, texture=tex, palette=pal, stats=stats, warnings=warnings)
