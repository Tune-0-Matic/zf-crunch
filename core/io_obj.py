"""Wavefront OBJ + MTL reader and writer. Static meshes only."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from . import mathutil
from .scene import Material, Mesh, Node, Scene, Texture
from .textures import resolve_scene_textures

log = logging.getLogger(__name__)


def _parse_mtl(path: Path) -> dict[str, Material]:
    """Parse an MTL file into materials keyed by name (texture paths relative to the MTL folder)."""
    mats: dict[str, Material] = {}
    cur: Material | None = None
    base = path.parent

    def tex(args: list[str]) -> Texture:
        # options like "-bm 1.0" come before the file name; the file name may contain spaces
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 1 + {"-o": 3, "-s": 3, "-t": 3, "-mm": 2}.get(args[i].lower(), 1)
        name = " ".join(args[i:]) if i < len(args) else args[-1]
        return Texture(path=str(base / name), name=name)

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        key, args = parts[0], parts[1:]
        lk = key.lower()
        if lk == "newmtl":
            cur = Material(name=" ".join(args) or f"material{len(mats)}")
            mats[cur.name] = cur
        elif cur is None or not args:
            continue
        elif lk == "kd":
            cur.base_color = (*map(float, args[:3]), cur.base_color[3])
        elif lk in ("d", "tr"):
            d = float(args[0])
            d = 1.0 - d if lk == "tr" else d
            cur.base_color = (*cur.base_color[:3], d)
            if d < 1.0:
                cur.alpha_mode = "BLEND"
        elif lk == "ke":
            cur.emissive = tuple(map(float, args[:3]))
        elif lk == "pm":
            cur.metallic = float(args[0])
        elif lk == "pr":
            cur.roughness = float(args[0])
        elif lk == "map_kd":
            cur.base_color_tex = tex(args)
        elif lk == "map_d":
            cur.opacity_tex = tex(args)
            cur.alpha_mode = "MASK"
        elif lk in ("map_bump", "bump", "norm", "map_kn"):
            cur.normal_tex = tex(args)
            if "-bm" in args:
                cur.normal_scale = float(args[args.index("-bm") + 1])
        elif lk == "map_ke":
            cur.emissive_tex = tex(args)
            if cur.emissive == (0.0, 0.0, 0.0):
                cur.emissive = (1.0, 1.0, 1.0)
        elif lk == "map_pm":
            cur.metallic_tex = tex(args)
            cur.metallic_channel = 0
            cur.metallic = max(cur.metallic, 1.0)
        elif lk in ("map_ao", "map_ka"):
            cur.occlusion_tex = tex(args)
    return mats


def read_obj(path: str | Path) -> Scene:
    """Read an OBJ (and its MTL files). Each 'o' (or 'g' when the file has no 'o') becomes a piece."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    use_o = any(l.startswith("o ") for l in lines)
    v, vc, vt, vn = [], [], [], []
    pieces: list[dict] = []
    materials: dict[str, Material] = {}
    mat_order: list[str] = []
    cur_mat = ""

    def new_piece(name: str) -> dict:
        p = {"name": name or f"piece{len(pieces)}", "corners": [], "mats": []}
        pieces.append(p)
        return p

    piece = new_piece(path.stem)
    for raw in lines:
        parts = raw.split()
        if not parts:
            continue
        k = parts[0]
        if k == "v":
            v.append([float(x) for x in parts[1:4]])
            vc.append([float(x) for x in parts[4:7]] if len(parts) >= 7 else [1.0, 1.0, 1.0])
        elif k == "vt":
            vt.append([float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0])
        elif k == "vn":
            vn.append([float(x) for x in parts[1:4]])
        elif k == "f":
            idx = []
            for tok in parts[1:]:
                s = tok.split("/")
                vi = int(s[0])
                ti = int(s[1]) if len(s) > 1 and s[1] else 0
                ni = int(s[2]) if len(s) > 2 and s[2] else 0
                idx.append((vi - 1 if vi > 0 else len(v) + vi,
                            (ti - 1 if ti > 0 else len(vt) + ti) if ti else -1,
                            (ni - 1 if ni > 0 else len(vn) + ni) if ni else -1))
            for i in range(1, len(idx) - 1):  # fan triangulation
                piece["corners"] += [idx[0], idx[i], idx[i + 1]]
                piece["mats"].append(cur_mat)
        elif (k == "o") or (k == "g" and not use_o):
            piece = new_piece(" ".join(parts[1:]))
        elif k == "usemtl":
            cur_mat = " ".join(parts[1:])
            if cur_mat not in mat_order:
                mat_order.append(cur_mat)
        elif k == "mtllib":
            mtl = path.parent / " ".join(parts[1:])
            if mtl.is_file():
                materials.update(_parse_mtl(mtl))
            else:
                log.warning("MTL file not found: %s", mtl)

    scene = Scene(source_path=str(path))
    names = mat_order or [""]
    for n in names:
        scene.materials.append(materials.get(n, Material(name=n or "default")))
    mat_index = {n: i for i, n in enumerate(names)}
    V = np.array(v, np.float32).reshape(-1, 3)
    VC = np.array(vc, np.float32).reshape(-1, 3)
    VT = np.array(vt, np.float32).reshape(-1, 2)
    VN = np.array(vn, np.float32).reshape(-1, 3)
    has_colors = bool(len(VC)) and not np.allclose(VC, 1.0)
    for p in pieces:
        if not p["corners"]:
            continue
        corners = np.array(p["corners"], np.int64)
        keys, inverse = np.unique(corners, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        uv = []
        if (keys[:, 1] >= 0).any():
            t = VT[np.clip(keys[:, 1], 0, None)]
            uv = [np.stack([t[:, 0], 1.0 - t[:, 1]], axis=1).astype(np.float32)]
        normals = VN[np.clip(keys[:, 2], 0, None)] if (keys[:, 2] >= 0).all() and len(VN) else None
        colors = None
        if has_colors:
            colors = np.concatenate([VC[keys[:, 0]], np.ones((len(keys), 1), np.float32)], axis=1)
        fm = np.array([mat_index.get(m, 0) for m in p["mats"]], np.int32)
        mesh = Mesh(name=p["name"], positions=V[keys[:, 0]], indices=inverse.reshape(-1, 3),
                    normals=normals, uvs=uv, colors=colors, face_materials=fm)
        scene.meshes.append(mesh)
        scene.nodes.append(Node(name=p["name"], mesh=len(scene.meshes) - 1))
    resolve_scene_textures(scene, path.parent)
    log.info("read OBJ %s: %d pieces, %d triangles", path.name, len(scene.nodes), scene.triangle_count)
    return scene


def save_texture(tex: Texture, out_dir: Path, stem: str, palette: np.ndarray | None = None) -> str:
    """Write or copy a texture next to an exported model; returns the file name used.
    palette ((K, 3) uint8) writes an indexed PNG."""
    if tex.data is not None:
        from .image_out import save_png
        name = f"{stem}.png"
        save_png(tex, out_dir / name, indexed=palette is not None, palette=palette)
        return name
    src = Path(tex.path)
    name = src.name
    if src.is_file() and src.resolve() != (out_dir / name).resolve():
        shutil.copyfile(src, out_dir / name)
    return name


def write_obj(scene: Scene, path: str | Path, texture_stem: str | None = None,
              palette: np.ndarray | None = None) -> list[str]:
    """Write every mesh node in world space. Returns warnings (rigging and pivots are not kept)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    warnings = []
    if scene.rigged or scene.clips:
        warnings.append("OBJ is static only: skeleton, skin weights and animation were not exported.")
    if len(scene.mesh_nodes()) > 1:
        warnings.append("OBJ has no per-object pivots: pieces are written in world space.")
    mtl_path = path.with_suffix(".mtl")
    stem = texture_stem or path.stem
    mtl = []
    for mi, m in enumerate(scene.materials):
        mtl += [f"newmtl {m.name}", "Ka 0 0 0", "Kd {:.6f} {:.6f} {:.6f}".format(*m.base_color[:3]),
                "Ks 0 0 0", f"d {m.base_color[3]:.6f}", "illum 1"]
        if m.base_color_tex is not None:
            name = save_texture(m.base_color_tex, path.parent, stem if len(scene.materials) == 1 else f"{stem}_{mi}",
                                palette)
            mtl.append(f"map_Kd {name}")
            if m.alpha_mode != "OPAQUE":
                mtl.append(f"map_d -imfchan m {name}")
        mtl.append("")
    mtl_path.write_text("\n".join(mtl), encoding="utf-8")

    out = [f"# ZF Crunch OBJ export", f"mtllib {mtl_path.name}"]
    world = scene.world_matrices()
    ov = ot = on = 0
    for ni in scene.mesh_nodes():
        node, mesh = scene.nodes[ni], scene.meshes[scene.nodes[ni].mesh]
        m = world[ni]
        pos = mathutil.transform_points(m, mesh.positions)
        nrm = mathutil.transform_normals(m, mesh.ensure_normals())
        out.append(f"o {node.name}")
        out += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in pos.tolist()]
        has_uv = bool(mesh.uvs)
        if has_uv:
            out += [f"vt {u:.6f} {1.0 - w:.6f}" for u, w in mesh.uvs[0].tolist()]
        out += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in nrm.tolist()]
        flip = np.linalg.det(m[:3, :3]) < 0
        tris = mesh.indices[:, ::-1] if flip else mesh.indices
        last = None
        for f, mat in zip((tris + 1).tolist(), mesh.face_materials.tolist()):
            if mat != last:
                out.append(f"usemtl {scene.materials[mat].name}")
                last = mat
            a, b, c = (x + ov for x in f)
            if has_uv:
                ta, tb, tc = (x + ot for x in f)
                na, nb, nc = (x + on for x in f)
                out.append(f"f {a}/{ta}/{na} {b}/{tb}/{nb} {c}/{tc}/{nc}")
            else:
                na, nb, nc = (x + on for x in f)
                out.append(f"f {a}//{na} {b}//{nb} {c}//{nc}")
        ov += len(pos)
        on += len(pos)
        ot += len(pos) if has_uv else 0
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    for w in warnings:
        log.warning(w)
    return warnings
