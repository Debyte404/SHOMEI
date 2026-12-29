# External solver baseline: Open3D correspondence RANSAC and FGR

This check asks how the native SHOMEI verifier compares with an optimized third-party
implementation on the **same** 1,256 held-out 3DLoMatch pairs, the same 768-query FCGF
correspondences, the same mutual-neighbor pool, the same three seeds (42, 43, 44) and the
same 2.9 ms verification deadline as the [paired benchmark](PAIRED_RESULTS.md).

The external library is **Open3D 0.20.0** (C++ with TBB). Open3D RANSAC takes an iteration
cap rather than a wall-clock limit, so iteration caps were calibrated on the RedKitchen
development split before the held-out runs. The comparison is a solver-level comparison:
the algorithms, scoring rules and per-iteration work differ.

## Methods

| Method | Input correspondences | Solver |
|---|---|---|
| `mutual` | 768 forward matches, mutual pool | SHOMEI Python mutual-neighbor RANSAC (adaptive harness) |
| `native_shortlist_refit_large` | 768 forward matches, mutual pool, top-4 alternates | SHOMEI native split shortlist + refit (section 4.2 verifier) |
| `open3d_ransac` | all 768 forward matches | Open3D `registration_ransac_based_on_correspondence`, no checker |
| `open3d_ransac_edge` | all 768 forward matches | Open3D correspondence RANSAC + `CorrespondenceCheckerBasedOnEdgeLength(0.9)` |
| `open3d_ransac_pool_edge` | mutual pool only | Open3D correspondence RANSAC + edge-length checker, pool-sized clouds |
| `open3d_fgr` | mutual pool only | Open3D `registration_fgr_based_on_correspondence`, default option, 0.10 m |

All Open3D RANSAC calls use `ransac_n=3`, `TransformationEstimationPointToPoint(with_scaling=False)`,
`RANSACConvergenceCriteria(max_iteration=..., confidence=0.999)` and a 0.10 m maximum
correspondence distance. `open3d_ransac*` use the 768 query points and their 768 matched
target points as source/target clouds (correspondence `(i, i)`); the pool variants use
only the mutual-pool points. Open3D evaluates a hypothesis by nearest-neighbour fitness
between the transformed source cloud and the target cloud (KD-tree), not by indexed
residual lookup. Its built-in edge-length checker verifies the three sampled
correspondences, the closest third-party analogue of SHOMEI's triple screening.

The Open3D transformations are converted to the same `Pose` convention and scored with
the same pose criterion as SHOMEI (rotation error ≤ 15°, translation error ≤ 0.30 m; see
[`shomei/external_baseline.py`](../shomei/external_baseline.py)).

## Calibration on RedKitchen (development split)

Protocol: 525 3DLoMatch RedKitchen pairs, one timed repetition per pair and configuration
(feature seed 42), two calibration passes; each pass was run independently. The cap for
each variant is the one with the highest **pooled on-time success rate** at 2.9 ms among
caps whose pooled median verification time does not exceed 2.9 ms.

| Variant | Cap | Pooled dev on-time success | Dev overruns | Dev median |
|---|---:|---:|---:|---:|
| `open3d_ransac` | **20** | 4.0% | 24 / 1,050 | 2.225 ms |
| `open3d_ransac_edge` | **4096** | 31.5% | 45 / 1,050 | 2.032 ms |
| `open3d_ransac_pool_edge` | **5120** | 43.3% | 1 / 1,050 | 1.450 ms |
| `open3d_fgr` | default | 4.6% | 276 / 1,050 | 1.684 ms |

The other tested caps were 16/20/24/28/32 for `open3d_ransac`, 2048–5120 for
`open3d_ransac_edge` and 1536–6144 for `open3d_ransac_pool_edge`. Full per-configuration
summaries are in [the development report](../results/open3d_dev_calibration/report.json)
and [its replay](../results/open3d_dev_calibration_replay/report.json).

## Held-out results (two timing passes, 7,536 trials per method)

Both passes reuse the 1,256 pairs and seeds; methods were interleaved in rotating order
per pair and seed, and cyclic garbage collection was paused during the passes. Verification
times include the solver call; wrapper construction for Open3D (`PointCloud`,
`Vector2iVector`) is done before the timer, mirroring the pre-loaded NumPy arrays passed
to SHOMEI. Open3D ran with its default 24-thread TBB pool; SHOMEI runs single-threaded.

| Method | On time and correct | Rate | Over 2.9 ms | Median | Maximum | Match + verify |
|---|---:|---:|---:|---:|---:|---:|
| `native_shortlist_refit_large` | **3,924 / 7,536** | **52.07%** | **0** | **1.096 ms** | **2.142 ms** | **5.589 ms** |
| `mutual` | 3,074 / 7,536 | 40.79% | 20 | 2.364 ms | 3.973 ms | 6.844 ms |
| `open3d_ransac_pool_edge` | 2,928 / 7,536 | 38.85% | 11 | 1.440 ms | 3.589 ms | 5.894 ms |
| `open3d_ransac_edge` | 1,735 / 7,536 | 23.02% | 955 | 2.188 ms | 10.868 ms | 6.708 ms |
| `open3d_ransac` | 295 / 7,536 | 3.91% | 757 | 2.428 ms | 5.555 ms | 6.921 ms |
| `open3d_fgr` | 158 / 7,536 | 2.10% | 2,634 | 1.952 ms | 122.494 ms | 6.735 ms |

Per pass, the split shortlist scored 52.07% / 52.07%, mutual RANSAC 40.82% / 40.76%, and
the best Open3D variant (`open3d_ransac_pool_edge`) 38.93% / 38.77%. The two passes differ
in individual per-trial outcomes because SHOMEI's timed search is timing-dependent.

### Interpretation and limits

- On these pairs, the best Open3D variant trails the SHOMEI split shortlist by 13.2
  percentage points in on-time success and trails even the Python mutual baseline by 1.9
  points, despite using 24 threads versus SHOMEI's one and a median runtime near the same
  budget. This is evidence about this protocol and host, not a general ranking of the
  libraries.
- Open3D RANSAC has no wall-clock cut-off. Its per-call time depends on iterations,
  thread scheduling and TBB overhead, so overruns occur; every overrun counts as a failure
  in the on-time column, exactly as for the SHOMEI methods.
- Open3D's per-hypothesis evaluation is different (KD-tree nearest-neighbour fitness over
  the point clouds, plus sampling with replacement) and its default TBB parallelism gives
  it substantially more CPU resources than the single-threaded SHOMEI kernel. The edge
  checker rejects an edge-length inconsistent sample before fitness evaluation; it is not
  the same test or threshold as SHOMEI's 2ε pairwise certificate.
- FGR is fast at the median but has a heavy tail (maximum 122 ms) and low success on these
  low-overlap correspondences.
- The full Open3D RANSAC implementation constructs 0.10 m inlier sets differently from
  SHOMEI's indexed residual masks, so inlier counts are not comparable directly; only the
  reference-pose success criterion and timings are compared.
- Matching time includes only the shared GPU FCGF matching (top-8 retrieval); feature
  loading is outside both timers. The deadline applies to verification only.

## Verify and reproduce

The saved trials are checked by a standard-library-only script:

```sh
python -m scripts.verify_external_baseline
```

It recomputes pose labels, on-time outcomes, overruns, medians and report totals from the
per-trial files, requires two distinct passes over the same 1,256 pairs × 3 seeds × 6
methods, and prints the pooled table.

Reproduction (requires the project `.venv`, the held-out archive and metadata, the
Windows x64 native scorer, and `pip install open3d==0.20.0`):

```powershell
$meta = 'data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks'
foreach ($destination in '.cache/open3d_dev_calibration', '.cache/open3d_dev_calibration_replay') {
    .\.venv\Scripts\python.exe -m shomei.external_baseline --metadata $meta --archive data/3DMatch-dev-full.zip --split dev --calibrate --output $destination
}
foreach ($destination in 'results/open3d_baseline', 'results/open3d_baseline_replay') {
    .\.venv\Scripts\python.exe -m shomei.external_baseline --metadata $meta --archive data/3DMatch-heldout-full.zip --split heldout --pause-gc --output $destination
}
.\.venv\Scripts\python.exe -m scripts.verify_external_baseline
```

## Files

- [Calibration report](../results/open3d_dev_calibration/report.json) ·
  [calibration trials](../results/open3d_dev_calibration/calibration.csv.gz) ·
  [calibration replay](../results/open3d_dev_calibration_replay/report.json)
- [Held-out pass 1 report](../results/open3d_baseline/report.json) ·
  [per-trial measurements](../results/open3d_baseline/pairs.csv.gz)
- [Held-out pass 2 report](../results/open3d_baseline_replay/report.json) ·
  [per-trial measurements](../results/open3d_baseline_replay/pairs.csv.gz)
