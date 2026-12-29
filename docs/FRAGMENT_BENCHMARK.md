# Held-out fragment benchmark

## Protocol

The initial run uses a seeded random sample of 16 official pairs per scene
and overlap split. The follow-through run evaluates all official pairs in the
same seven held-out scenes with identical inference settings. RedKitchen served
as the development smoke test. The pair-selection seed is 42.
Report the two overlap splits separately. Pairs share fragments within a scene,
so the report also includes individual scene summaries.

The dataset uses [3DMatch fragments](https://3dmatch.cs.princeton.edu/),
[3DMatch and 3DLoMatch pair lists](https://github.com/prs-eth/OverlapPredator/tree/8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks),
and [SC²-PCR++'s published frozen FCGF descriptor archive](https://github.com/ZhiChen902/SC2-PCR-plusplus#3dmatch).
FCGF is a pretrained point-cloud descriptor. [FCGF source and paper](https://github.com/chrischoy/FCGF).
The public archive contains feature vectors and their 3D coordinates in metres.
The pair lists supply relative evaluation poses. Published pair lists determine
which fragments are tested. Pose values are used only to measure the results, and
are projected to the closest proper rotation to absorb the reference log's
rounding and small deviations from orthogonality.

- Query up to 256 points drawn from each source fragment. Search up to 5,000
  independently sampled target points. The inference inputs include points
  outside overlap, and reference poses never determine which points are sampled.
- Evaluate three complete maps on the same samples. Use raw cosine nearest
  neighbors, per-cloud mean-centred cosine nearest neighbors, and confidence-ordered
  assignment to unused targets among the top eight raw neighbors with a
  nearest-neighbor fallback.
- Select maps using raw collision count, disjoint geometric pairs, disjoint
  geometric cliques, mean normalized descriptor margin, mutual-neighbor count,
  and fitted RANSAC consensus. Keep the first candidate on ties.
- Use a 0.10 m tolerance both to score reference-pose inliers and to certify
  residual outliers. The raw collision count is a comparison score because
  residual inliers may share targets.
- Estimate a proper source-to-target pose using 512 seeded three-point RANSAC
  draws. Compare fitting from all queries against mutual-neighbor, Lowe-ratio
  (`<= 0.90`), and spectral-compatibility seed pools for raw FCGF matches. The
  spectral baseline uses 10 power iterations over soft pairwise distance
  compatibility, retaining one quarter of queries. It follows the classical
  spectral-ranking idea. [Leordeanu and Hebert, ICCV 2005](https://publications.ri.cmu.edu/a-spectral-technique-for-correspondence-problems-using-pairwise-constraints).
- Define a successful pose as having at most 15° rotation error and 0.30 m
  translation error. This is the experiment's declared success criterion.
  Published 3DMatch registration recall uses a different metric, and direct
  comparison to that leaderboard would be misleading.
- Report pose success, correspondence inlier rates, coverage and precision of
  seed pools, candidate-order concordance, baseline pose failure at fixed
  retention levels, certificate tightness, and measured timings. Simulate
  pruning against the recorded exhaustive verifier and assert that its selected
  candidate is preserved. Estimated pruning cost includes certificates for the
  two alternative maps. It excludes descriptor generation shared by both paths.

## Reproduce

Use the existing project GPU environment. Fetch the pinned metadata and only the
descriptor archive members needed for the fixed sample.

```powershell
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$dataRoot = 'data/overlap-predator'
New-Item -ItemType Directory -Force $dataRoot | Out-Null
curl.exe -fLsS "https://codeload.github.com/prs-eth/OverlapPredator/zip/$revision" -o "$dataRoot/source.zip"
Expand-Archive "$dataRoot/source.zip" $dataRoot
$metadata = "$dataRoot/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m scripts.fetch_fragment_subset --metadata $metadata --output data/3DMatch-heldout-16.zip --max-pairs-per-scene 16
.\.venv\Scripts\python.exe -m shomei.fragment_benchmark --metadata $metadata --archive data/3DMatch-heldout-16.zip --output results/fragment_heldout --max-pairs-per-scene 16
```

Both commands accept the same split, scene pair limit and seed. The complete
held-out run requests descriptors for every pair in the seven test scenes.

```powershell
.\.venv\Scripts\python.exe -m scripts.fetch_fragment_subset --metadata $metadata --output data/3DMatch-heldout-full.zip --max-pairs-per-scene 0
.\.venv\Scripts\python.exe -m shomei.fragment_benchmark --metadata $metadata --archive data/3DMatch-heldout-full.zip --output results/fragment_heldout_full
.\.venv\Scripts\python.exe -m scripts.plot_fragment_benchmark results/fragment_heldout_full/report.json results/fragment_heldout_full/risk_coverage.png
.\.venv\Scripts\python.exe -m scripts.profile_residual_certificate results/fragment_heldout_full/certificate_scaling.json
```

Matching, certificate, verification and total pair timings start with cached
pretrained descriptors.
