# Controlled Blender room experiment

A small, readable synthetic room with two rendered RGB views and an exact
camera-reference pose. It is a controlled sanity check for the SHOMEI verifier
and a visual demonstration: the geometry is simple enough to read by eye, while
the materials have distinct textures, normal maps and lighting.

## Files

- `make_textures.py` — generates the tileable albedo and normal-map PNGs in
  `textures/` (oak floor, walnut, geometric rug, mustard/teal fabrics, striped
  vase, geometric print, plaster).
- `build_scene.py` — builds the room in Blender 5.3, renders `view_a.png` and
  `view_b.png` at 2400 x 1800 with Cycles (256 samples), saves `room.blend`,
  writes `scene_meta.json`, and samples visible surfaces from each camera into
  `cloud_a.npz` / `cloud_b.npz` (2.5 mm synthetic measurement noise).
- `register_views.py` — computes FPFH features (4 cm voxel, 0.10 m normals,
  0.20 m FPFH radius), matches up to 768 source queries to the four best target
  choices, runs the mutual-neighbor baseline and SHOMEI's native split
  shortlist, and writes the overlay boards, `projection.json` and `registration_report.json`.
- `make_paper_figures.py` — composites the clean paper figures from the saved
  renders and overlays.

## Run

From the repository root (Windows path to Blender shown for this machine):

```powershell
.\.venv\Scripts\python.exe experiments\blender_room\make_textures.py
& 'E:\SteamLibrary\steamapps\common\Blender\blender.exe' --background --factory-startup `
    --python experiments\blender_room\build_scene.py -- --output results\blender_room --samples 256
.\.venv\Scripts\python.exe experiments\blender_room\register_views.py `
    --input results\blender_room --output results\blender_room
```

The camera matrices in `scene_meta.json` project onto the individual RGB
renders. The separate `sampling_K` defines the common cloud window.
The stored `uv` arrays use this window before noise. Run
`python experiments/blender_room/make_paper_figures.py` after registration
to rebuild Figures 6 and 7.

The built scene, renders, point clouds, overlays and report are in
[`results/blender_room`](../../results/blender_room). See
[`docs/BLENDER_ROOM.md`](../../docs/BLENDER_ROOM.md) for the protocol, numbers
and limits.

## What is in the room

Floor and walls: oak floor, warm plaster, teal wainscot with battens and cream
trim, and a six-pane window that supplies the key light. Furnishings: patterned
geometric rug, walnut console with a blue/cream/ochre striped ceramic vase,
three book covers and a small bowl, brass table lamp with a warm shade, mustard
armchair with a teal cushion, stylised corner plant, and a framed geometric
print. All materials use a Principled BSDF with at least one image texture and a
generated normal map where it helps the surface read.
