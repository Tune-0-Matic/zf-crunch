"""Run inside Blender: print each mesh object's evaluated triangle count and world bounds (Blender Z-up),
for checking ZF Crunch's .blend reader. Modifiers other than Mirror are disabled first, because the
reader only applies Mirror.
blender --background --factory-startup --python tools/blender_blend_check.py -- file.blend"""
import sys

import bpy

path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
for ob in bpy.data.objects:
    for md in ob.modifiers:
        if md.type != "MIRROR":
            md.show_viewport = False
dg = bpy.context.evaluated_depsgraph_get()
in_scene = bool(bpy.context.scene.objects)  # library/asset files open with an empty scene: take every object
for ob in sorted(bpy.data.objects, key=lambda o: o.name):
    if ob.type != "MESH" or ob.hide_viewport or ob.hide_render:
        continue
    if in_scene and (not ob.visible_get() or any(c.hide_render for c in ob.users_collection)):
        continue
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    ws = [ev.matrix_world @ v.co for v in me.vertices]
    if ws:
        lo = [min(w[i] for w in ws) for i in range(3)]
        hi = [max(w[i] for w in ws) for i in range(3)]
        uv = me.uv_layers.active.data if me.uv_layers.active else None
        # mean over unique (position, uv) pairs: independent of how n-gons are triangulated
        pairs = {(*(round(c, 4) for c in me.vertices[lp.vertex_index].co), round(uv[lp.index].uv[0], 4),
                  round(uv[lp.index].uv[1], 4)) for lp in me.loops} if uv else set()
        mu = [sum(p[3 + k] for p in pairs) / max(len(pairs), 1) for k in (0, 1)]
        print("OBJ\t%s\t%d\t%s\t%.5f %.5f" % (ob.name, len(me.loop_triangles), " ".join("%.4f" % x for x in lo + hi), *mu))
    ev.to_mesh_clear()
