"""Build and render the controlled Blender room demo for SHOMEI.

Run from the repository root with Blender in background mode:

    blender --background --factory-startup --python experiments/blender_room/build_scene.py -- \
        --output results/blender_room

The scene is intentionally simple to read: warm wood floor, teal wainscot,
patterned rug, walnut console, striped ceramic vase, colourful books, framed
geometric print, mustard armchair, plant and a window as the key light. Two
cameras view the same corner from different angles. The script renders the two
2400 x 1800 RGB views, saves the blend file, and exports visible surface
samples from each camera as point clouds with the exact ground-truth relative
camera pose.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEX = HERE / "textures"

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ROOT / "results" / "blender_room")
parser.add_argument("--samples", type=int, default=256)
parser.add_argument("--width", type=int, default=2400)
parser.add_argument("--height", type=int, default=1800)
parser.add_argument("--draft", action="store_true")
args = parser.parse_args(argv)
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------------------
# Scene and render setup
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = max(16, args.samples // 3) if args.draft else args.samples
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 5
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 3
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.03
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
except Exception as exc:
    print("GPU setup fallback:", exc)
    scene.cycles.device = "CPU"

width = 600 if args.draft else args.width
height = 450 if args.draft else args.height
scene.render.resolution_x = width
scene.render.resolution_y = height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "8"
scene.render.film_transparent = False
scene.render.use_file_extension = True
scene.render.fps = 24
try:
    scene.view_settings.view_transform = "AgX"
except TypeError:
    pass
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
scene.view_settings.exposure = 0.25
scene.unit_settings.system = "METRIC"
scene.world = bpy.data.worlds.new("RoomWorld")
scene.world.use_nodes = True
world_bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
world_bg.inputs["Color"].default_value = (0.025, 0.035, 0.055, 1)
world_bg.inputs["Strength"].default_value = 0.55


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_material(name, *, color=None, albedo=None, normal=None, normal_strength=1.0,
                  roughness=0.5, metallic=0.0, emission=None, emission_strength=0.0,
                  uv_scale=(1.0, 1.0)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if color is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    if albedo is not None:
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(TEX / albedo), check_existing=True)
        tex.image.colorspace_settings.name = "sRGB"
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if normal is not None:
        coord = nodes.new("ShaderNodeTexCoord") if albedo is None else nodes.get("Texture Coordinate")
        mapping = nodes.new("ShaderNodeMapping") if albedo is None else nodes.get("Mapping")
        if albedo is None:
            mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
            links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(TEX / normal), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        links.new(tex.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


mat_floor = make_material("Floor oak", albedo="wood_floor_albedo.png", normal="wood_floor_normal.png",
                          normal_strength=0.9, roughness=0.38, uv_scale=(3.2, 3.2))
mat_walnut = make_material("Walnut", albedo="wood_walnut_albedo.png", normal="wood_walnut_normal.png",
                           normal_strength=0.8, roughness=0.34, uv_scale=(1.8, 1.8))
mat_plaster = make_material("Warm plaster", color=srgb_to_linear([0.87, 0.82, 0.73]),
                            normal="plaster_normal.png", normal_strength=0.35, roughness=0.86)
mat_teal = make_material("Teal wainscot", color=srgb_to_linear([0.065, 0.22, 0.235]),
                         normal="plaster_normal.png", normal_strength=0.25, roughness=0.48)
mat_trim = make_material("Warm cream trim", color=srgb_to_linear([0.90, 0.86, 0.78]),
                         normal="plaster_normal.png", normal_strength=0.25, roughness=0.46)
mat_rug = make_material("Geometric rug", albedo="rug_albedo.png", normal="rug_normal.png",
                        normal_strength=1.2, roughness=0.92)
mat_mustard = make_material("Mustard upholstery", albedo="fabric_mustard_albedo.png",
                            normal="fabric_mustard_normal.png", normal_strength=1.0, roughness=0.88,
                            uv_scale=(2.5, 2.5))
mat_fabric_teal = make_material("Teal cushion", albedo="fabric_teal_albedo.png",
                                normal="fabric_teal_normal.png", normal_strength=1.0, roughness=0.86,
                                uv_scale=(2.0, 2.0))
mat_brass = make_material("Brass", color=(0.83, 0.59, 0.24), metallic=1.0, roughness=0.24)
mat_black = make_material("Matte black", color=(0.018, 0.022, 0.027), roughness=0.36)
mat_ceramic_cream = make_material("Cream ceramic", color=srgb_to_linear([0.88, 0.82, 0.69]), roughness=0.18)
mat_ceramic_dark = make_material("Dark ceramic", color=srgb_to_linear([0.08, 0.16, 0.19]), roughness=0.22)
mat_vase = make_material("Striped vase", albedo="vase_albedo.png", normal="vase_normal.png",
                         normal_strength=0.8, roughness=0.16, uv_scale=(1.0, 1.0))
mat_poster = make_material("Geometric print", albedo="poster_art.png", normal="poster_normal.png",
                           normal_strength=0.25, roughness=0.72, uv_scale=(1.0, 1.0))
mat_pages = make_material("Book pages", color=srgb_to_linear([0.88, 0.84, 0.73]), roughness=0.85)
mat_book_red = make_material("Book brick", color=srgb_to_linear([0.62, 0.17, 0.12]), roughness=0.6)
mat_book_blue = make_material("Book cobalt", color=srgb_to_linear([0.10, 0.22, 0.42]), roughness=0.55)
mat_book_yellow = make_material("Book ochre", color=srgb_to_linear([0.82, 0.56, 0.14]), roughness=0.6)
mat_leaf = make_material("Leaf green", color=srgb_to_linear([0.10, 0.35, 0.12]), roughness=0.42)
mat_leaf_light = make_material("Leaf light", color=srgb_to_linear([0.24, 0.50, 0.16]), roughness=0.46)
mat_pot = make_material("Terracotta", color=srgb_to_linear([0.61, 0.28, 0.14]), roughness=0.7,
                        normal="plaster_normal.png", normal_strength=0.25)
mat_soil = make_material("Soil", color=srgb_to_linear([0.09, 0.07, 0.05]), roughness=0.95)
mat_lamp_shade = make_material("Lamp shade", color=srgb_to_linear([0.96, 0.82, 0.57]),
                               roughness=0.55, emission=(1.0, 0.63, 0.31), emission_strength=0.9)
mat_sky = make_material("Window daylight", color=(0.55, 0.75, 1.0), roughness=1.0,
                        emission=(0.52, 0.72, 1.0), emission_strength=3.0)
mat_floor_trim = mat_teal


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def bevel(obj, width=0.012, segments=2):
    mod = obj.modifiers.new("Soft edges", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"


def smooth(obj):
    for poly in obj.data.polygons:
        poly.use_smooth = True


def cube(name, center, size, mat, rot=(0, 0, 0), soft=0.012, smooth_faces=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_material(obj, mat)
    if soft > 0:
        bevel(obj, soft)
    if smooth_faces:
        smooth(obj)
    return obj


def plane(name, center, size_xy, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_plane_add(size=1, location=center, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.scale = (size_xy[0], size_xy[1], 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_material(obj, mat)
    return obj


def cylinder(name, p0, p1, radius, mat, vertices=24):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=d.length,
                                        location=(p0 + p1) * 0.5)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    assign_material(obj, mat)
    smooth(obj)
    return obj


def cone(name, p0, p1, r0, r1, mat, vertices=24):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=r0, radius2=r1, depth=d.length,
                                    location=(p0 + p1) * 0.5)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    assign_material(obj, mat)
    smooth(obj)
    return obj


def sphere(name, center, scale, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=center, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_material(obj, mat)
    smooth(obj)
    return obj


def lathe(name, profile, segments, mat, center=(0, 0, 0), rot_z=0.0, uv_scale=(1.0, 1.0)):
    """Lathe a (z, radius) profile; profile runs bottom to top. UV v follows z."""
    verts, faces, uvs = [], [], []
    zs = [z for z, _ in profile]
    z0, z1 = min(zs), max(zs)
    for z, r in profile:
        for j in range(segments):
            a = 2 * math.pi * j / segments
            verts.append((r * math.cos(a), r * math.sin(a), z))
    rings = len(profile)
    for i in range(rings - 1):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            c, d = (i + 1) * segments + (j + 1) % segments, (i + 1) * segments + j
            faces.append((a, b, c, d))
    # bottom and top fans
    bottom_center = len(verts); verts.append((0, 0, profile[0][0]))
    top_center = len(verts); verts.append((0, 0, profile[-1][0]))
    for j in range(segments):
        faces.append((bottom_center, (j + 1) % segments, j))
        faces.append((top_center, (rings - 1) * segments + j, (rings - 1) * segments + (j + 1) % segments))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if vi < rings * segments:
                ring, j = divmod(vi, segments)
                u = j / segments
                v = (profile[ring][0] - z0) / max(1e-9, z1 - z0)
            else:
                u, v = 0.5, 0.0 if vi == bottom_center else 1.0
            uv_layer.data[li].uv = (u * uv_scale[0], v * uv_scale[1])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center
    obj.rotation_euler = (0, 0, rot_z)
    assign_material(obj, mat)
    smooth(obj)
    return obj


# ---------------------------------------------------------------------------
# Room shell
# ---------------------------------------------------------------------------
plane("Floor", (0, 0, 0), (4.7, 4.7), mat_floor)
plane("Ceiling", (0, 0, 2.9), (4.7, 4.7), mat_plaster)
# Back wall at y = 2.30, extending to ceiling.
cube("Back wall", (0, 2.36, 1.45), (4.72, 0.12, 2.90), mat_plaster, soft=0)
# Teal wainscot + rails + battens on the back wall.
cube("Back wainscot", (0, 2.285, 0.475), (4.60, 0.05, 0.95), mat_teal, soft=0)
cube("Back baseboard", (0, 2.245, 0.065), (4.60, 0.06, 0.13), mat_trim, soft=0.008)
cube("Back chair rail", (0, 2.245, 0.975), (4.60, 0.075, 0.075), mat_trim, soft=0.01)
for idx, x in enumerate(np.linspace(-1.85, 1.85, 6)):
    cube(f"Back wainscot batten {idx}", (float(x), 2.243, 0.50), (0.045, 0.032, 0.78), mat_trim, soft=0.008)

# Left wall at x = -2.30 with a window opening y in [0.25, 1.65], z in [0.95, 2.35].
WIN_Y0, WIN_Y1, WIN_Z0, WIN_Z1 = 0.10, 1.55, 1.00, 2.38
left_center_x = -2.36
# Lower teal wainscot across the whole left wall.
cube("Left wainscot", (-2.285, 0, 0.475), (0.05, 4.60, 0.95), mat_teal, soft=0)
cube("Left baseboard", (-2.245, 0, 0.065), (0.06, 4.60, 0.13), mat_trim, soft=0.008)
cube("Left chair rail", (-2.245, 0, 0.975), (0.075, 4.60, 0.075), mat_trim, soft=0.01)
# Upper plaster pieces around the window.
cube("Left wall front of window", (left_center_x, (-2.30 + WIN_Y0) / 2, 1.925),
     (0.12, WIN_Y0 + 2.30, 1.95), mat_plaster, soft=0)
cube("Left wall behind window", (left_center_x, (WIN_Y1 + 2.30) / 2, 1.925),
     (0.12, 2.30 - WIN_Y1, 1.95), mat_plaster, soft=0)
cube("Left wall above window", (left_center_x, (WIN_Y0 + WIN_Y1) / 2, (WIN_Z1 + 2.90) / 2),
     (0.12, WIN_Y1 - WIN_Y0, 2.90 - WIN_Z1), mat_plaster, soft=0)
for idx, y in enumerate(np.linspace(-2.15, -0.18, 3)):
    cube(f"Left wainscot batten {idx}", (-2.243, float(y), 0.50), (0.032, 0.045, 0.78), mat_trim, soft=0.008)
# Window frame and mullions.
frame_mat = mat_trim
x_frame = -2.215
yw, zh = WIN_Y1 - WIN_Y0, WIN_Z1 - WIN_Z0
yc, zc = (WIN_Y0 + WIN_Y1) / 2, (WIN_Z0 + WIN_Z1) / 2
cube("Window sill", (-2.12, yc, WIN_Z0 - 0.035), (0.26, yw + 0.22, 0.07), frame_mat, soft=0.015)
cube("Window frame bottom", (x_frame, yc, WIN_Z0 + 0.035), (0.09, yw, 0.07), frame_mat, soft=0.012)
cube("Window frame top", (x_frame, yc, WIN_Z1 - 0.035), (0.09, yw, 0.07), frame_mat, soft=0.012)
cube("Window frame front", (x_frame, WIN_Y0 + 0.035, zc), (0.09, 0.07, zh), frame_mat, soft=0.012)
cube("Window frame back", (x_frame, WIN_Y1 - 0.035, zc), (0.09, 0.07, zh), frame_mat, soft=0.012)
for y in (WIN_Y0 + yw / 3, WIN_Y0 + 2 * yw / 3):
    cube("Window mullion", (x_frame, y, zc), (0.075, 0.045, zh), frame_mat, soft=0.008)
cube("Window transom", (x_frame, yc, zc), (0.075, yw, 0.045), frame_mat, soft=0.008)
# Emissive sky pane outside the opening. It is visible to the camera and lights
# the room, but does not block the sun rays travelling through the opening.
window_glow = plane("Window daylight", (-2.49, yc, zc), (1.8, 1.7), mat_sky, rot=(0, math.radians(-90), 0))
try:
    window_glow.visible_shadow = False
except Exception:
    pass

# Right wall closes the room for the oblique left camera.
cube("Right wall", (2.36, 0, 1.45), (0.12, 4.72, 2.90), mat_plaster, soft=0)
cube("Right wainscot", (2.285, 0, 0.475), (0.05, 4.60, 0.95), mat_teal, soft=0)
cube("Right baseboard", (2.245, 0, 0.065), (0.06, 4.60, 0.13), mat_trim, soft=0.008)
cube("Right chair rail", (2.245, 0, 0.975), (0.075, 4.60, 0.075), mat_trim, soft=0.01)
for idx, y in enumerate(np.linspace(-1.85, 1.85, 6)):
    cube(f"Right wainscot batten {idx}", (2.243, float(y), 0.50), (0.032, 0.045, 0.78), mat_trim, soft=0.008)

# ---------------------------------------------------------------------------
# Rug
# ---------------------------------------------------------------------------
cube("Patterned rug", (0.08, 0.38, 0.011), (2.95, 2.05, 0.022), mat_rug, soft=0.006)
# Thin fringe strips for texture on the two short ends.
for x in (0.08 - 1.50, 0.08 + 1.50):
    for i in range(9):
        y = 0.38 - 0.90 + i * 0.225
        cube("Rug fringe", (x, y, 0.016), (0.09, 0.085, 0.012), mat_trim, soft=0.004)

# ---------------------------------------------------------------------------
# Console table and objects
# ---------------------------------------------------------------------------
TABLE_X, TABLE_Y, TABLE_TOP = 0.28, 1.93, 0.78
TABLE_W, TABLE_D = 1.68, 0.46
cube("Console top", (TABLE_X, TABLE_Y, TABLE_TOP), (TABLE_W, TABLE_D, 0.055), mat_walnut, soft=0.02)
cube("Console apron", (TABLE_X, TABLE_Y, TABLE_TOP - 0.085), (TABLE_W - 0.12, TABLE_D - 0.07, 0.12), mat_walnut, soft=0.015)
for i, dx in enumerate((-0.68, 0.68)):
    for j, dy in enumerate((-0.16, 0.16)):
        x, y = TABLE_X + dx, TABLE_Y + dy
        cone(f"Console leg {i}{j}", (x, y, 0.0), (x * 0.99 + TABLE_X * 0.01, y, TABLE_TOP - 0.04),
             0.020, 0.033, mat_walnut)
# Drawer front and brass knobs.
cube("Console drawer", (TABLE_X, TABLE_Y - TABLE_D / 2 - 0.006, TABLE_TOP - 0.085),
     (0.60, 0.018, 0.085), mat_walnut, soft=0.01)
for dx in (-0.18, 0.18):
    sphere("Brass knob", (TABLE_X + dx, TABLE_Y - TABLE_D / 2 - 0.035, TABLE_TOP - 0.085),
           (0.018, 0.018, 0.018), mat_brass)

# Framed geometric print on the back wall.
POSTER_X, POSTER_Z = TABLE_X, 1.93
POSTER_W, POSTER_H = 1.20, 0.86
poster_y = 2.235
plane("Poster image", (POSTER_X, poster_y, POSTER_Z), (POSTER_W, POSTER_H), mat_poster,
      rot=(math.radians(90), 0, 0))
frame_border = 0.045
frame_depth = 0.045
cube("Poster frame top", (POSTER_X, poster_y + 0.02, POSTER_Z + POSTER_H / 2 + frame_border / 2),
     (POSTER_W + 2 * frame_border, frame_depth, frame_border), mat_walnut, soft=0.012)
cube("Poster frame bottom", (POSTER_X, poster_y + 0.02, POSTER_Z - POSTER_H / 2 - frame_border / 2),
     (POSTER_W + 2 * frame_border, frame_depth, frame_border), mat_walnut, soft=0.012)
cube("Poster frame left", (POSTER_X - POSTER_W / 2 - frame_border / 2, poster_y + 0.02, POSTER_Z),
     (frame_border, frame_depth, POSTER_H), mat_walnut, soft=0.012)
cube("Poster frame right", (POSTER_X + POSTER_W / 2 + frame_border / 2, poster_y + 0.02, POSTER_Z),
     (frame_border, frame_depth, POSTER_H), mat_walnut, soft=0.012)
# Small paper mat inside the frame for contrast.
plane("Poster mat", (POSTER_X, poster_y + 0.002, POSTER_Z), (POSTER_W + 0.07, POSTER_H + 0.07), mat_trim,
      rot=(math.radians(90), 0, 0))
# Re-place image slightly in front of the mat (the mat call above must not cover it).
poster_img = bpy.data.objects["Poster image"]
poster_img.location.y = poster_y - 0.008
m = poster_img.data.materials[0]
# Re-link plane order: the poster plane was created first; move its y further into room.
poster_img.location.y = poster_y - 0.008
mat_trim_test = None

# Striped vase on the console.
VASE_X, VASE_Y = TABLE_X + 0.18, TABLE_Y - 0.01
vase_profile = [(0.00, 0.070), (0.025, 0.082), (0.08, 0.125), (0.16, 0.165), (0.25, 0.155),
                (0.33, 0.110), (0.39, 0.078), (0.44, 0.070), (0.48, 0.092), (0.50, 0.090)]
lathe("Striped ceramic vase", vase_profile, 48, mat_vase, center=(VASE_X, VASE_Y, TABLE_TOP + 0.03),
      uv_scale=(1.0, 1.0))
# Inner dark mouth disk for the open vase top.
lathe("Vase interior", [(0.505, 0.080), (0.508, 0.060), (0.47, 0.045)], 32, mat_ceramic_dark,
      center=(VASE_X, VASE_Y, TABLE_TOP + 0.03))

# A few dried stems in the vase for a distinctive silhouette.
for i, (dx, dz, bend) in enumerate(((-0.03, 0.38, -0.06), (0.015, 0.47, 0.03), (0.055, 0.33, 0.08))):
    p0 = Vector((VASE_X + dx * 0.4, VASE_Y, TABLE_TOP + 0.50))
    p1 = Vector((VASE_X + dx + bend, VASE_Y + 0.01, TABLE_TOP + 0.50 + dz))
    cylinder(f"Vase stem {i}", p0, p1, 0.006, mat_walnut, vertices=8)
    sphere(f"Vase seed head {i}", p1, (0.032, 0.032, 0.055), mat_ceramic_cream)

# Stack of oversized books.
for i, (dx, dy, ang, mat, thick) in enumerate((
        (0.65, -0.02, 0.06, mat_book_red, 0.042),
        (0.66, -0.03, -0.13, mat_book_blue, 0.040),
        (0.64, -0.01, 0.18, mat_book_yellow, 0.036))):
    z = TABLE_TOP + 0.028 + sum((0.042, 0.040, 0.036)[:i]) + thick / 2
    cube(f"Book cover {i}", (TABLE_X + dx, TABLE_Y + dy, z), (0.32, 0.23, thick), mat,
         rot=(0, 0, ang), soft=0.012)
    cube(f"Book pages {i}", (TABLE_X + dx, TABLE_Y + dy, z), (0.30, 0.21, thick * 0.72), mat_pages,
         rot=(0, 0, ang), soft=0.008)
# A tiny cream ceramic bowl beside the books.
lathe("Small ceramic bowl", [(0.0, 0.045), (0.02, 0.085), (0.06, 0.105), (0.085, 0.10)], 32,
      mat_ceramic_cream, center=(TABLE_X - 0.27, TABLE_Y - 0.05, TABLE_TOP + 0.028))

# Brass table lamp on the left of the console.
LAMP_X, LAMP_Y = TABLE_X - 0.60, TABLE_Y + 0.02
lathe("Lamp base", [(0.0, 0.09), (0.015, 0.10), (0.10, 0.075), (0.13, 0.034)], 32, mat_brass,
      center=(LAMP_X, LAMP_Y, TABLE_TOP + 0.028))
cylinder("Lamp stem", (LAMP_X, LAMP_Y, TABLE_TOP + 0.16), (LAMP_X, LAMP_Y, TABLE_TOP + 0.56), 0.013, mat_brass)
# Shade as a tapered cone shell (closed cone is fine with emission).
cone("Lamp shade", (LAMP_X, LAMP_Y, TABLE_TOP + 0.65), (LAMP_X, LAMP_Y, TABLE_TOP + 0.79),
     0.155, 0.095, mat_lamp_shade, vertices=40)
# warm bulb light inside shade
bpy.ops.object.light_add(type="POINT", location=(LAMP_X, LAMP_Y, TABLE_TOP + 0.68))
lamp_light = bpy.context.object
lamp_light.name = "Lamp bulb"
lamp_light.data.energy = 32
lamp_light.data.color = (1.0, 0.58, 0.28)
lamp_light.data.shadow_soft_size = 0.045

# ---------------------------------------------------------------------------
# Armchair with mustard upholstery and teal cushion
# ---------------------------------------------------------------------------
CHAIR_CENTER = Vector((-1.05, 0.58, 0.0))
CHAIR_YAW = math.radians(-20)


def chair_pt(local):
    v = Vector(local)
    v.rotate(Matrix.Rotation(CHAIR_YAW, 3, "Z"))
    return CHAIR_CENTER + v


def chair_cube(name, local_center, size, mat, local_rot=(0, 0, 0), soft=0.035):
    rot = Matrix.Rotation(CHAIR_YAW, 4, "Z") @ Matrix.Rotation(local_rot[2], 4, "Z") \
        @ Matrix.Rotation(local_rot[1], 4, "Y") @ Matrix.Rotation(local_rot[0], 4, "X")
    return cube(name, chair_pt(local_center), size, mat, rot=tuple(rot.to_euler()), soft=soft, smooth_faces=True)


# Splayed walnut legs.
for i, (lx, ly) in enumerate(((-0.29, -0.25), (0.29, -0.25), (-0.29, 0.25), (0.29, 0.25))):
    p0 = chair_pt((lx * 0.92, ly * 0.92, 0.0))
    p1 = chair_pt((lx, ly, 0.36))
    cone(f"Chair leg {i}", p0, p1, 0.022, 0.034, mat_walnut)
# Walnut seat frame.
chair_cube("Chair frame", (0, 0, 0.33), (0.66, 0.62, 0.075), mat_walnut, soft=0.025)
# Mustard seat and back cushions.
chair_cube("Chair seat cushion", (0, -0.02, 0.43), (0.72, 0.66, 0.17), mat_mustard, soft=0.055)
chair_cube("Chair back cushion", (0, 0.315, 0.77), (0.72, 0.17, 0.62), mat_mustard,
           local_rot=(math.radians(-9), 0, 0), soft=0.065)
# Arms and side panels.
for side, sx in (("L", -0.42), ("R", 0.42)):
    chair_cube(f"Chair arm {side}", (sx, 0.04, 0.56), (0.15, 0.72, 0.45), mat_mustard, soft=0.05)
    chair_cube(f"Chair arm front {side}", (sx, -0.33, 0.42), (0.15, 0.13, 0.30), mat_mustard, soft=0.04)
# Teal throw cushion leaning on the backrest.
chair_cube("Chair throw cushion", (0.12, 0.17, 0.64), (0.38, 0.12, 0.36), mat_fabric_teal,
           local_rot=(math.radians(-16), 0, math.radians(7)), soft=0.05)

# ---------------------------------------------------------------------------
# Potted plant in the back-left corner
# ---------------------------------------------------------------------------
PLANT_X, PLANT_Y = -1.78, 1.72
lathe("Plant pot", [(0.0, 0.19), (0.03, 0.22), (0.30, 0.26), (0.34, 0.28), (0.37, 0.25)], 40,
      mat_pot, center=(PLANT_X, PLANT_Y, 0.0))
cylinder("Soil surface", (PLANT_X, PLANT_Y, 0.365), (PLANT_X, PLANT_Y, 0.375), 0.24, mat_soil, vertices=40)
# Stylised broad leaves and petioles.
leaf_data = [
    (0.00, 0.00, 0.38, 0.00, 0.42, 0.76, 0.24, 0.050, 0.26, mat_leaf),
    (0.04, 0.02, 0.66, 0.40, 0.95, 0.22, 0.22, 0.055, 0.30, mat_leaf_light),
    (-0.02, 0.03, 0.55, -0.42, 0.86, 0.20, 0.22, 0.050, 0.28, mat_leaf),
    (0.02, -0.02, 0.48, 0.30, 0.72, 0.48, 0.18, 0.045, 0.25, mat_leaf_light),
    (-0.03, -0.02, 0.50, -0.31, 0.75, 0.36, 0.18, 0.045, 0.26, mat_leaf),
    (0.00, 0.04, 0.72, 0.16, 1.18, 0.20, 0.20, 0.045, 0.27, mat_leaf_light),
    (0.05, 0.01, 0.60, 0.55, 0.92, 0.44, 0.20, 0.045, 0.25, mat_leaf),
    (-0.04, 0.00, 0.62, -0.55, 0.90, 0.40, 0.20, 0.045, 0.26, mat_leaf_light),
]
for i, (lx, ly, z0, ex, ez, ey, sx, sy, sz, mat) in enumerate(leaf_data):
    base = Vector((PLANT_X + lx, PLANT_Y + ly, z0))
    tip = Vector((PLANT_X + ex, PLANT_Y + ey, ez))
    mid = (base + tip) * 0.5
    cylinder(f"Plant stem {i}", base, tip, 0.016, mat_leaf, vertices=10)
    leaf_center = base.lerp(tip, 0.68)
    direction = tip - base
    quat = direction.to_track_quat("Z", "Y")
    leaf = sphere(f"Plant leaf {i}", leaf_center, (sx, sy, sz), mat)
    leaf.rotation_euler = quat.to_euler()

# A small woven basket / side object near the console for extra scale, with normal texture.
lathe("Woven basket", [(0.0, 0.17), (0.03, 0.20), (0.25, 0.23), (0.30, 0.24)], 32,
      mat_mustard, center=(-0.02, 1.48, 0.0), uv_scale=(2, 2))

# ---------------------------------------------------------------------------
# Lights
# ---------------------------------------------------------------------------
def area_light(name, location, target, energy, color, size, shape="DISK"):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.name = name
    light.data.energy = energy
    light.data.color = color
    light.data.shape = shape
    light.data.size = size
    direction = Vector(target) - Vector(location)
    light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return light


# Warm sun-like key through the left window.
area_light("Window key", (-3.0, 0.82, 1.85), (0.35, 0.85, 0.90), 180, (1.0, 0.80, 0.58), 1.35, "RECTANGLE")
# Narrow warm sun through the window opening, casting mullion shadows across the room.
bpy.ops.object.light_add(type="SUN", location=(-3.2, 0.8, 2.2))
sun = bpy.context.object
sun.name = "Window sun"
sun.data.energy = 7.0
sun.data.color = (1.0, 0.82, 0.64)
sun.data.angle = math.radians(2.5)
sun_dir = Vector((0.76, -0.36, -0.54))
sun.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
# Cool sky fill from the open front-right side.
area_light("Cool fill", (2.3, -1.7, 2.55), (0.0, 0.55, 1.0), 260, (0.57, 0.74, 1.0), 2.6)
# Soft ceiling bounce.
area_light("Ceiling bounce", (0.0, -0.2, 2.82), (0.0, 0.55, 0.8), 85, (1.0, 0.90, 0.78), 1.8)
# Gentle front fill to keep the shadow side readable.
area_light("Front fill", (-0.2, -2.1, 1.7), (0.1, 0.75, 1.05), 70, (0.82, 0.87, 1.0), 1.5)


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
def make_camera(name, location, target, lens=32.0):
    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.object
    cam.name = name
    cam.data.lens = lens
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.dof.use_dof = False
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cam


aim_a, aim_b = (0.02, 1.22, 1.00), (0.02, 1.20, 1.00)
cam_a = make_camera("Camera_A", (-1.62, -2.06, 1.57), aim_a, lens=29.5)
cam_b = make_camera("Camera_B", (1.76, -1.72, 1.62), aim_b, lens=31.0)


def camera_cv_matrix(cam):
    """Return camera-to-world rotation and translation in OpenCV axes (x right, y down, z forward)."""
    mat = cam.matrix_world.copy()
    R_b = np.array(mat.to_3x3(), dtype=float)
    t = np.array(mat.translation, dtype=float)
    S = np.diag([1.0, -1.0, -1.0])
    return R_b @ S, t


def render_camera(cam, path):
    scene.camera = cam
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


scene.camera = cam_a
bpy.context.view_layer.update()
render_camera(cam_a, OUT / ("view_a_draft.png" if args.draft else "view_a.png"))
render_camera(cam_b, OUT / ("view_b_draft.png" if args.draft else "view_b.png"))
scene.camera = cam_a
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "room.blend"))

# ---------------------------------------------------------------------------
# Camera metadata
# ---------------------------------------------------------------------------
R_a, t_a = camera_cv_matrix(cam_a)
R_b, t_b = camera_cv_matrix(cam_b)


def render_intrinsics(cam):
    # Horizontal sensor fit, square pixels and zero lens shift.
    f = width * cam.data.lens / cam.data.sensor_width
    return [[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]]


# Preserve the common angular sampling window of the recorded clouds. The
# image of B has a narrower field of view, so use its own K for projection.
K = render_intrinsics(cam_a)
fx, fy = K[0][0], K[1][1]
# Relative pose mapping source view A camera coordinates into target view B camera coordinates.
R_rel = R_b.T @ R_a
t_rel = R_b.T @ (t_a - t_b)
meta = {
    "width": width,
    "height": height,
    "camera_a": {"location": list(t_a), "R_wc": R_a.tolist(), "target": aim_a, "K": K},
    "camera_b": {"location": list(t_b), "R_wc": R_b.tolist(), "target": aim_b, "K": render_intrinsics(cam_b)},
    "sampling_K": K,
    "reference_pose": {"R": R_rel.tolist(), "t": t_rel.tolist()},
    "blender_engine": scene.render.engine,
    "samples": scene.cycles.samples,
}
(OUT / "scene_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

# ---------------------------------------------------------------------------
# Export visible surface samples as camera-frame point clouds
# ---------------------------------------------------------------------------
if not args.draft:
    print("Sampling visible surfaces for point clouds ...")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rng = np.random.default_rng(42)
    sample_points = []
    sample_objects = []
    sample_mats = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if obj.name.startswith("Window daylight"):
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        if len(mesh.loop_triangles) == 0:
            eval_obj.to_mesh_clear()
            continue
        verts = np.array([obj.matrix_world @ v.co for v in mesh.vertices], dtype=float)
        tris = np.array([list(t.vertices) for t in mesh.loop_triangles], dtype=int)
        if len(tris) == 0:
            eval_obj.to_mesh_clear()
            continue
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        total_area = float(areas.sum())
        if total_area < 1e-8:
            eval_obj.to_mesh_clear()
            continue
        count = int(np.clip(total_area * 650, 160, 1400))
        pick = rng.choice(len(tris), size=count, p=areas / areas.sum())
        u = rng.random(count)
        v = rng.random(count)
        flip = u + v > 1
        u[flip] = 1 - u[flip]
        v[flip] = 1 - v[flip]
        p = v0[pick] + (v1[pick] - v0[pick]) * u[:, None] + (v2[pick] - v0[pick]) * v[:, None]
        sample_points.append(p)
        sample_objects.extend([obj.name] * count)
        mat_name = obj.data.materials[0].name if obj.data.materials else "none"
        sample_mats.extend([mat_name] * count)
        eval_obj.to_mesh_clear()
    points_world = np.vstack(sample_points)
    print("surface samples:", len(points_world), "objects:", len([o for o in scene.objects if o.type == "MESH"]))

    def visible_cloud(cam, R_wc, t_wc, name):
        # Camera coordinates in OpenCV convention.
        pc = (points_world - t_wc) @ R_wc
        z = pc[:, 2]
        ok = z > 0.25
        uv = np.zeros((len(pc), 2))
        uv[ok] = np.column_stack((fx * pc[ok, 0] / z[ok] + K[0][2], fy * pc[ok, 1] / z[ok] + K[1][2]))
        # Keep the same angular border margin as the original 1200 x 900 sampling,
        # so increasing render resolution does not change the sampled cloud.
        margin_x, margin_y = width * (2.0 / 1200.0), height * (2.0 / 900.0)
        ok &= ((uv[:, 0] >= margin_x) & (uv[:, 0] < width - margin_x)
               & (uv[:, 1] >= margin_y) & (uv[:, 1] < height - margin_y))
        origin = Vector(t_wc)
        keep = []
        # Ray cast only points inside the frustum and within a sensible depth range.
        for idx in np.flatnonzero(ok):
            wp = Vector(points_world[idx])
            direction = wp - origin
            dist = direction.length
            if dist > 6.5 or dist < 0.25:
                continue
            direction.normalize()
            hit, loc, normal, face, obj, matrix = scene.ray_cast(depsgraph, origin, direction, distance=dist + 0.02)
            if hit and (Vector(loc) - wp).length < 0.045:
                keep.append(idx)
        keep = np.array(keep, dtype=int)
        # Independent Gaussian noise on all three coordinates. Saved uv is
        # in the common sampling window, before noise, not the render pixels.
        cloud = pc[keep].copy()
        cloud += rng.normal(0.0, 0.0025, size=cloud.shape)
        np.savez_compressed(OUT / name, points=cloud, uv=uv[keep],
                            object_id=np.array([sample_objects[i] for i in keep]),
                            material=np.array([sample_mats[i] for i in keep]))
        print(name, "visible cloud points:", len(cloud))
        return cloud

    visible_cloud(cam_a, R_a, t_a, "cloud_a.npz")
    visible_cloud(cam_b, R_b, t_b, "cloud_b.npz")
    print("Saved", OUT)
