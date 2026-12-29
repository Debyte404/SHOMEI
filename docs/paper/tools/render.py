"""Blender background script. Run after replay.py, from the SHOMEI root."""
from pathlib import Path
import sys
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector

root = Path(__file__).resolve().parents[3]
preview = "--draft" in sys.argv
out = root / (".cache/paper" if preview else "docs/paper/figures")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    if any(d.use for d in prefs.devices):
        scene.cycles.device = "GPU"
except (TypeError, RuntimeError):
    pass
scene.cycles.samples = 4 if preview else 32
scene.cycles.max_bounces = 3
scene.cycles.use_denoising = True
scene.render.resolution_x = 640 if preview else 1840
scene.render.resolution_y = 480 if preview else 1380
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG" if preview else "JPEG"
scene.render.image_settings.quality = 97
suffix = "png" if preview else "jpg"
scene.render.image_settings.color_mode = "RGB"
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
world = scene.world.node_tree
back = world.nodes.get("Background")
path = world.nodes.new("ShaderNodeLightPath")
mix = world.nodes.new("ShaderNodeMixRGB")
mix.inputs[1].default_value = (0.57, 0.62, 0.72, 1)
mix.inputs[2].default_value = (1, 1, 1, 1)
world.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
world.links.new(mix.outputs[0], back.inputs[0])
for pos, power, size in [((-3,-4,7),690,4), ((4,4,4),500,3)]:
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.data.energy, lamp.data.size = power, size
    lamp.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add()
camera = scene.camera = bpy.context.object
camera.data.type = "ORTHO"

# Expand a small smooth sphere at each measured point, without meshing across gaps.
bm = bmesh.new()
bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.026)
bm.verts.index_update()
unit = np.asarray([tuple(v.co) for v in bm.verts])
cells = np.asarray([[v.index for v in f.verts] for f in bm.faces])
bm.free()


def spheres(name, points, rgb):
    verts = (points[:, None, :] + unit).reshape(-1, 3)
    faces = (cells + (len(unit)*np.arange(len(points)))[:, None, None]).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype("f").ravel())
    mesh.loops.add(3*len(faces))
    mesh.loops.foreach_set("vertex_index", faces.astype("i").ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3*len(faces), 3, dtype="i"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = 0.38
    mesh.materials.append(mat)
    return obj


def remove(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)


for case, view in [("hotel", (-3.1,-5.5,2.4)), ("loss", (-2.6,-5,3.6))]:
    # Convert camera coordinates (right, down, forward) to Blender's Z-up frame.
    with np.load(root / ".cache/paper" / (case + ".npz")) as data:
        clouds = {k: data[k][:, [0, 2, 1]] * [1, 1, -1] for k in data}
    target = spheres("Target", clouds["target"], (0.008, 0.204, 0.265))
    frame = (-Vector(view)).to_track_quat("-Z", "Y")
    camera.rotation_euler = frame.to_euler()
    axes = np.array(frame.to_matrix())
    keys = ["raw", "mutual", "split", "reference"] if case == "hotel" else ["mutual", "split", "reference"]
    ratio = 1.08 if case == "hotel" else 4/3
    scene.render.resolution_x = round(scene.render.resolution_y * ratio)
    bounds = []
    for key in keys:
        proj = np.vstack([clouds[key], clouds["target"]]) @ axes
        bounds.append((proj.max(0) - proj.min(0), (proj.max(0) + proj.min(0))/2))
    camera.data.ortho_scale = max(max(s[0], ratio*s[1]) for s, _ in bounds) * 1.085
    for key, (_, mid) in zip(keys, bounds):
        camera.location = Vector(axes @ mid) + Vector(view).normalized()*10
        source = spheres("Source", clouds[key], (0.83, 0.164, 0.021))
        scene.render.filepath = str(out / f"{case}-{key}.{suffix}")
        bpy.ops.render.render(write_still=True)
        remove(source)
    remove(target)
