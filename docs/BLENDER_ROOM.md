# Controlled Blender room: two synthetic views, one known pose

This is a controlled sanity check and visual demonstration for SHOMEI, separate
from the real-scan benchmarks. A simple, readable room was built in Blender with
deliberately distinct textures, normal maps, materials and warm/cool lighting;
two cameras photograph it from different angles. Visible surface samples from
each view are matched with FPFH descriptors and registered with SHOMEI; the
rendered photos and the exact Blender camera pose let us see what is tracked and
whether the estimated pose is correct.

![Two Blender room views, reference overlay and SHOMEI overlay](../results/blender_room/registration_board.png)

![Inlier feature matches between the two views](../results/blender_room/matches_board.png)

## Scene and data

- **Room:** a compact interior corner with oak plank floor (albedo + normal
  map), warm plaster walls, deep teal wainscot with cream battens/rails,
  patterned geometric rug (albedo + weave normal), walnut console, striped
  ceramic vase (albedo + normal), three oversized books, cream bowl, brass
  lamp with emissive shade, mustard armchair with weave normal and teal cushion,
  corner plant, and a framed geometric print. The left wall has a six-pane
  window with an emissive sky pane and a warm sun/area key, balanced by cool
  fill and a small warm lamp. All textures/normal maps are generated
  deterministically by `experiments/blender_room/make_textures.py`; the scene is
  built by `experiments/blender_room/build_scene.py`.
- **Views:** Camera A at `(-1.62, -2.06, 1.57)` metres looking toward the
  console/chair corner; Camera B at `(1.76, -1.72, 1.62)` looking back across
  the same corner from the other side. Both render at 2400 x 1800 with Cycles
  (256 samples, denoise, OptiX GPU) and share the same room, lights and
  materials.
- **Point clouds:** a shared sample of the evaluated meshes is filtered by ray
  casting from each camera. Independent Gaussian noise has a standard deviation
  of 2.5 mm on each coordinate. Both clouds use the angular window of A
  (`sampling_K` in the metadata). The saved `uv` values are coordinates in
  that window before noise. The RGB renders have different lenses, 29.5 mm
  for A and 31 mm for B. Overlays and match endpoints use each render's
  own intrinsic matrix. The sampling window is slightly wider than image B.
  This gives 13,026 points in View A and 13,098 in View B. The exact relative
  camera pose from Blender is the reference; no ICP is used for the benchmark
  result or the overlay poses. (The photos were already rendered from Blender
  cameras; points are in those camera frames.)
- **Matching/verification:** Open3D FPFH on a 4 cm voxel with normals radius
  0.10 m (30 nn) and FPFH radius 0.20 m (100 nn). Up to 768 source queries, four
  target choices per query, mutual pool; epsilon = 0.08 m, seed 42. The demo
  uses a 1 s budget so the solver is not timing-limited; this is **not** a 2.9 ms
  timing claim.

## Result

| Method | Rotation error | Translation error | Inliers | Pose |
|---|---:|---:|---:|---|
| Mutual-neighbor RANSAC | 0.95 deg | 0.0533 m | 47 | passes (15 deg / 0.30 m) |
| SHOMEI native split shortlist + refit | **0.32 deg** | **0.0174 m** | **48** | passes |

The exact relative pose was recovered to sub-degree / centimetre accuracy (0.32°,
0.0174 m) by the native split shortlist on this controlled pair. Both methods
pass the pose tolerance; the native result is much closer to the reference and
takes 462 fitted/scored hypotheses in the recorded run. Of 406 mutual matches,
37 land within 8 cm of the reference-matched 3D point; 45 of all top-1 matches
and 96 of the top-4 shortlists contain a reference-consistent match, so the
problem is not a trivial identity alignment. The two bottom panels of the
registration board use the same cyan/orange convention: cyan is the target cloud
(View B), orange is the source cloud from View A transformed by the pose;
reference and SHOMEI overlays are visually almost indistinguishable.

For display, source points are filtered at a squared
nearest-target distance of 0.075 m², independently of the 0.08 m inlier test.
Before clipping to the frame, 4,846 points pass at the reference pose and
4,848 at the estimate. These are display counts, not visibility or overlap
measurements. The [projection record](../results/blender_room/projection.json)
stores the counts and selected query indices. The match board shows a
spatially spread subset of the 48 inlier queries, preferring
same-object pairs for readability; all 20 shown matches fall within the reference
tolerance, compared with 45 of 48 in the full set. Object labels guide
selection for the illustration. The reference pose determines line colour.
Neither enters the solver.

## Limits

This is a synthetic, single-room sanity check with clean geometry, generated
textures, exact camera intrinsics and only 2.5 mm point noise. It does not
demonstrate real-sensor noise robustness, cross-sensor generalization or a
deadline guarantee. It complements, and does not replace, the scan
experiments in [PAIRED_RESULTS.md](PAIRED_RESULTS.md),
[EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md) and
[UNSEEN_SCENES.md](UNSEEN_SCENES.md).

## Files and reproduction

- Scene/texture generator: [`experiments/blender_room/build_scene.py`](../experiments/blender_room/build_scene.py),
  [`experiments/blender_room/make_textures.py`](../experiments/blender_room/make_textures.py)
- Registration/overlay script: [`experiments/blender_room/register_views.py`](../experiments/blender_room/register_views.py)
- Renders and overlays: `results/blender_room/` (`view_a.png`, `view_b.png`,
  `registration_board.png`, `matches_board.png`, `overlay_reference_b.png`,
  `overlay_estimate_b.png`)
- Records: [`registration_report.json`](../results/blender_room/registration_report.json),
  [`scene_meta.json`](../results/blender_room/scene_meta.json), `room.blend`
- Commands: see [`experiments/blender_room/README.md`](../experiments/blender_room/README.md);
  `python -m scripts.verify_claims` checks the recorded Blender-room claim
  against `registration_report.json`.
