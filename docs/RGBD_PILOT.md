# Phase 1: GPU / RGB-D pilot

This is a reproducible pipeline check, not a publishable result or a final benchmark.

## Run (Windows, Python 3.12)

From this project's root:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1
powershell -ExecutionPolicy Bypass -File scripts/fetch_rgbd.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_pilot.ps1
```

These scripts install into .venv, cache models and GPU wheel files under .cache,
and store original data archives under data. They do not alter global Python,
CUDA, the driver, or PATH. PyTorch 2.10.0 + CUDA 13.0 and torchvision 0.25.0
are an official matched pair: https://pytorch.org/get-started/previous-versions/.

## Method

- Frozen ImageNet ResNet-18 intermediate layers 1/2/3 and multiscale concatenation;
  cosine nearest-neighbor matching. Local color patches are a simple nonlearned
  baseline, and greedy unique assignment is a separate one-to-one comparison.
- Use reference camera poses and aligned RGB-D depths to form a unique, shuffled
  discrete matched subset: project source grid pixels and retain a unique target
  pixel if the backprojected 3D residual is <= epsilon (default 3cm).
- Reference poses and IDs are not used to compare descriptor predictions or
  choose a candidate; they ARE used to build the matched subset. This is an
  oracle-filtered, full-overlap pilot, not blind pose estimation or an open-set test.
- Rank the same five complete candidate mappings using count, geometry, combined
  bound or mean cosine margin. Ties favor the first candidate, with the original
  layer2 baseline first. Evaluate exact constructed IDs only after selection.
- Record all candidate accuracy/bounds and selection outcomes, including failures.
  Certificate time and matching time are logged separately; the matching timer
  excludes backbone inference. No training performed.

## Data provenance and caveats

- Open3D SampleRedwoodRGBDImages: 5 rendered living-room1 RGB-D frames, based on
  ICL-NUIM, https://redwood-data.org/indoor/dataset.html. Cite Choi et al. and Handa
  et al. per the dataset page.
- Open3D SampleFountainRGBDImages: 33 color/depth frames and estimated poses,
  https://www.open3d.org/docs/latest/tutorial/pipelines/color_map_optimization.html.
  Camera calibration/pose values are approximate. Exact ID refers to the
  constructed projection reference, not incontrovertible physical identity.
- The data download manifests, source URLs and hashes are in scripts/fetch_rgbd.ps1.
- Pretrained ResNet weights are downloaded from the official torchvision model zoo.
- A handful of closely related frame pairs from two scenes are smoke tests, not
  independent test scenes. Candidate selection could be worse. Do not tune on
  this pilot then report it as held-out performance. Next: fixed protocol on a
  separate benchmark with partial overlap, pose noise, real learned point
  descriptors, stronger matchers, coverage, and end-to-end latency.

`results/*_cpu_smoke` contains preliminary CPU run outputs and
`results/*_gpu` contains results when the GPU run finishes. The JSON and CSV
are the auditable source of all metrics.
