"""Run inside Blender: import an FBX and print what Blender sees (for checking ZF Crunch's FBX writer).
blender --background --factory-startup --python tools/blender_fbx_check.py -- file.fbx [seconds ...]"""
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=args[0])
sc = bpy.context.scene
fps = sc.render.fps / sc.render.fps_base


def bounds(t: float):
    sc.frame_set(int(round(t * fps)) + 1)  # the FBX importer shifts keys by anim_offset=1 frame
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
    tris = 0
    for ob in sc.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        tris += len(me.loop_triangles)
        for v in me.vertices:
            w = ev.matrix_world @ v.co
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
        ev.to_mesh_clear()
    return tris, lo, hi


meshes = [o for o in sc.objects if o.type == "MESH"]
tris = bounds(0.0)[0]
print("CHECK", "meshes=%d" % len(meshes), "armatures=%d" % sum(o.type == "ARMATURE" for o in sc.objects),
      "actions=%d" % len(bpy.data.actions), "tris=%d" % tris, "images=%d" % len(bpy.data.images), "fps=%g" % fps)
for t in [float(a) for a in args[1:]] or [0.0]:
    _, lo, hi = bounds(t)
    print("BOUNDS", t, " ".join("%.4f" % x for x in (*lo, *hi)))
