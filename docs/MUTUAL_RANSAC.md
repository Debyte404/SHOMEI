# Certificate-guided mutual-neighbor RANSAC

The experiment tests whether distance-conflict certificates improve pose
estimation when mutual FCGF neighbors already define the RANSAC seed pool.
All variants score poses on the same complete nearest-neighbor map and use
the same rigid solver, consensus ordering, and refinement.

## Method

First compute the residual certificate on the mutual-neighbor pool. Its
upper bound can rule out the existence of three simultaneous inliers in
that pool. Otherwise, examine proposed triplets using the same distance
conflicts that generate the certificate. If any edge in the triplet has
distance discrepancy greater than twice the residual tolerance, at least
one seed correspondence must be an outlier under any single rigid pose.
Discard that triplet before fitting a pose. A triplet that passes still
requires fitting and verification.

This screening targets three-inlier seeds. A triplet containing an outlier
can sometimes generate a pose with support from other matches, so the filter
can also change which useful hypotheses enter the search.

## Protocol

Use all 1,256 3DLoMatch pairs in the seven scenes from the earlier held-out
benchmark. These are the same test scenes, with inference settings from
the [fragment benchmark](FRAGMENT_BENCHMARK.md). Freeze descriptor sampling
at seed 42 and repeat RANSAC with seeds 42, 43, and 44. Use the 0.10 m residual
tolerance and the 15°/0.30 m pose-success criterion. Reference poses are
used after fitting. Runs within a scene share fragments and repeats share
their correspondence maps, so report effects by seed and by scene alongside
the aggregate.

| Variant | Draws available | Maximum fitted triplets |
|---|---:|---|
| Mutual-neighbor baseline | 512 | Distinct-index draws among the first 512 |
| Mutual-neighbor double budget | 1,024 | Distinct-index draws among the first 1,024 |
| Certificate, same draws | 512 | Passing triplets among the first 512 |
| Certificate with resampling | 8,192 | Same cap as the 512-draw baseline |

All variants for a pair and seed share prefixes of the same proposal stream.
The resampling arm consumes a larger stream of inexpensive proposals and
limits expensive rigid fits to the baseline count. Fitted counts include
triplets later rejected by the solver for degeneracy. Verification time
includes certificate construction and screening where applicable. Descriptor
matching is shared across methods. Methods run in rotating order to balance
their position in the timing sequence.

## Results

Certificate-guided resampling raised pose success from **39.41% to 43.84%**
across 1,256 low-overlap pairs and three runs per pair. The gain was
**4.43 percentage points**. It held in all seven scenes and for all three
RANSAC seeds. The scene-level gains ranged from 2.45 to 6.23 points.

| Method | Successful runs | Pose success | Median three-point fits | Median verification |
|---|---:|---:|---:|---:|
| Mutual-neighbor baseline | 1,485 / 3,768 | 39.41% | 490 | 5.30 ms |
| Mutual-neighbor double budget | 1,564 / 3,768 | 41.51% | 976 | 11.00 ms |
| Certificate, same draws | 1,458 / 3,768 | 38.69% | 34 | 1.09 ms |
| Certificate with resampling | 1,652 / 3,768 | 43.84% | 480 | 5.70 ms |

Resampling recovered 301 failures and lost 134 successes relative to
512-draw mutual RANSAC. Relative to double-budget mutual RANSAC, it
recovered 219 failures and lost 131 successes. Filtering the original
512 draws alone saved 79% of median verification time at a cost of 0.72
percentage points of pose success.

The resampling arm stayed within the baseline's fit cap on every run.
Every pool's clique bound allowed at least three inliers, so the improvement
came from screening and replacing conflicting triplets. The same-seed
mutual baseline reproduced all 1,256 prior pose-success flags, consensus
counts, and mutual-pool counts. The full run took 93 seconds on the RTX
4060 Laptop GPU and i7-14650HX host. Correspondence matching used CUDA.
The verification timings cover CPU certificate filtering and rigid fitting.

The measurements cover the FCGF correspondences and pose-success criterion
defined above. The 3,768 runs repeat 1,256 geometry pairs, and the report
includes both seed and scene breakdowns.

[Summary and breakdowns](../results/mutual_certificate_3dlomatch/report.json) ·
[Per-pair results](../results/mutual_certificate_3dlomatch/pairs.csv)

## Reproduce

Use the descriptor archive and metadata from the full run of the
[fragment benchmark](FRAGMENT_BENCHMARK.md).

```powershell
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m shomei.mutual_benchmark --metadata $metadata
```
