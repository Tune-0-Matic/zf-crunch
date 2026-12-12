"""Run inside Blender: build the .blend fixture used by tests/test_m5_blend.py.
blender --background --factory-startup --python tools/blender_blend_fixture.py -- out.blend"""
import math
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def image(name, colours, alpha=None):
    img = bpy.data.images.new(name, 4, 4, alpha=True)
    px = []
    for i in range(16):
        r, g, b = colours[i % len(colours)]
        px += [r, g, b, 1.0 if alpha is None else alpha[i % len(alpha)]]
    img.pixels = px
    img.pack()
    return img


def principled(name, img=None, alpha_from_image=False, emission=None, normal_img=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_from_image:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.0
    if normal_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = normal_img
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.5
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def add(kind, name, collection=None, **kw):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kw)
    ob = bpy.context.active_object
    ob.name = name
    if collection is not None:
        for c in ob.users_collection:
            c.objects.unlink(ob)
        collection.objects.link(ob)
    return ob


checker = image("checker", [(1, 0, 0), (0, 0, 1)])
fence = image("fence", [(0, 1, 0)], alpha=[1, 0])
bump = image("bump_nrm", [(0.5, 0.5, 1)])

box = add("cube", "Box", location=(1, 2, 3), rotation=(math.radians(30), 0, math.radians(45)))
box.scale = (1, 2, 1)
box.data.materials.append(principled("Checker", checker, normal_img=bump))

child = add("cylinder", "Child", vertices=8, location=(4, 0, 0))
bpy.context.view_layer.update()
child.parent = box
child.matrix_parent_inverse = box.matrix_world.inverted()
child.rotation_mode = "QUATERNION"
child.rotation_quaternion = (0.9238795, 0.0, 0.3826834, 0.0)

half = add("plane", "Half", location=(-3, 0, 0))
half.modifiers.new("Mirror", "MIRROR").use_axis = (True, False, False)
half.data.materials.append(principled("Fence", fence, alpha_from_image=True))

two = add("cube", "TwoMat", location=(0, -4, 0))
two.data.materials.append(principled("Red", None))
two.data.materials.append(principled("Glow", None, emission=(1.0, 0.5, 0.0)))
two.material_slots[1].link = "OBJECT"
two.material_slots[1].material = bpy.data.materials["Glow"]
for i, poly in enumerate(two.data.polygons):
    poly.material_index = 0 if i < 3 else 1

ngon = add("circle", "Ngon", vertices=6, fill_type="NGON", location=(0, 4, 0))
ngon.rotation_mode = "ZYX"
ngon.rotation_euler = (0.3, 0.2, 0.1)

for cname, setup in (("Excluded", "exclude"), ("HiddenVP", "hide_viewport"), ("NoRender", "hide_render")):
    col = bpy.data.collections.new(cname)
    scene.collection.children.link(col)
    add("cube", f"Ghost_{cname}", collection=col, location=(0, 0, 20))
    if setup == "exclude":
        bpy.context.view_layer.layer_collection.children[cname].exclude = True
    else:
        setattr(col, setup, True)
hidden = add("cube", "GhostObject", location=(0, 0, 30))
hidden.hide_viewport = True

bpy.ops.wm.save_as_mainfile(filepath=out)
print("WROTE", out)
