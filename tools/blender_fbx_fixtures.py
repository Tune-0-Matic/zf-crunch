"""Run inside Blender: convert every *_src.glb / listed .glb in a folder into a Blender-written FBX.
blender --background --factory-startup --python tools/blender_fbx_fixtures.py -- <folder> [extra.glb ...]"""
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
folder = Path(args[0])
sources = sorted(folder.glob("*_src.glb")) + [Path(a) for a in args[1:]]
for src in sources:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    out = folder / (src.stem.replace("_src", "") + "_blender.fbx")
    bpy.ops.export_scene.fbx(filepath=str(out), bake_anim=True, add_leaf_bones=False, path_mode="COPY",
                             embed_textures=True)
    print("WROTE", out)
