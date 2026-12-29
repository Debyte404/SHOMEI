# Certificate sampling at matched verification time

The [preceding experiment](MUTUAL_RANSAC.md) improved pose success with
certificate-filtered resampling, with a 0.40 ms increase in median
verification time over mutual-neighbor RANSAC. This milestone compares
samplers that receive the same 5.30 ms verification budget. The value
matches the median previously measured for the 512-draw mutual baseline.

## Optimizations

Use the certificate's distance tests to create a graph whose edges mark
correspondences that can pass the pairwise condition for being inliers.
Generate a seed by sampling an edge and then sampling one of its common
neighbors. The three selected vertices therefore pass all three distance
tests. Each triangle can be generated through any of its three edges.
Weighting each edge by its number of common neighbors makes the triangle
proposals uniform before duplicate removal.

The supported sampler uses squared common-neighbor counts on three of
every four draws, favouring edges with more compatible alternatives.
Every fourth draw uses the uniform-triangle law. Both direct samplers
remove repeated unordered triplets before fitting. The distance tests
are the same tests used by the residual certificate. The direct samplers
can detect an empty triangle set during graph construction and therefore
skip the separate greedy clique-count pass.

The replenished rejection sampler reuses a single conflict matrix and
filters successive blocks of 2,048 independent triplet draws. It fits
each surviving unordered triplet at most once and requests another
block when it runs out of seeds, up to 32,768 raw draws. This tests
whether the earlier rejection sampler can use time left after exhausting
its fixed stream of 8,192 proposals.

The fast-filter ablation keeps the exact original rejection stream and
skips the greedy clique-count pass. If that pass proves fewer than three
inliers are possible, every triplet necessarily contains a conflict
edge. The triplet filter would therefore reject every seed anyway.
This ablation preserves which seeds are offered to the timed solver.

All methods use the same batched rigid solver, consensus and refinement
rules. Squared residual accumulation avoids a separate array of squared
XYZ coordinates. Verification starts before seed preparation and ends
after refinement. The timed search tries small batches within the
remaining budget, sets aside 0.20 ms for refinement, and uses only
batches completed before the search cutoff. Timing includes sampler
setup and any late batch. Report measured overrun rates because the
benchmark runs on a shared desktop operating system.

## Evaluation design

Use 525 RedKitchen 3DLoMatch pairs for development comparison of uniform
and supported triangle sampling. Choose the sampler by highest
development pose success under the common budget. Evaluate the chosen
sampler on the seven other 3DLoMatch scenes, using 1,256 pairs and seeds
42–44. In both comparisons, include ordinary mutual-neighbor RANSAC and
the earlier certificate-rejection approach under the same timed solver.
The ordinary solver may use more than 512 draws if they fit within the
budget. CUDA descriptor matching is shared and measured outside the
verification budget. Pose success uses the [preceding milestone's
criterion](MUTUAL_RANSAC.md).

Also measure the 512-draw baseline on RedKitchen with the shared,
optimized scorer. Use its current development median, rounded to 0.1 ms,
as a second budget for all methods. This checks parity against the
current fixed-draw implementation as well as the earlier 5.30 ms baseline.
Compare replenishment with the supported sampler on RedKitchen before
running the replenished method on the same seven evaluation scenes.

## Results at the 5.30 ms budget

| Run | Method | Pose success | Median verification | 95th percentile |
|---|---|---:|---:|---:|
| Direct sampling | Mutual-neighbor RANSAC | 41.43% | 5.191 ms | 5.311 ms |
| Direct sampling | Fixed certificate rejection | 44.21% | 3.691 ms | 5.234 ms |
| Direct sampling | Supported triangle sampling | 43.66% | 5.187 ms | 5.292 ms |
| Replenishment | Mutual-neighbor RANSAC | 41.27% | 5.199 ms | 5.328 ms |
| Replenishment | Fixed certificate rejection | 44.16% | 3.803 ms | 5.257 ms |
| Replenishment | Replenished certificate rejection | 43.92% | 5.219 ms | 5.392 ms |

Supported triangles gained 2.23 percentage points over their matched
mutual-neighbor baseline. Replenished rejection gained 2.65 points
over its own baseline, recovering 258 failed runs and losing 158
successful runs. Fixed rejection achieved slightly higher success with
lower median time in both comparisons. The extended stream and
support-weighted proposals produced more opportunities to fit poses,
while additional consensus candidates could also displace a correct pose.

[Direct-sampling report](../results/timed_certificate_heldout/report.json) ·
[Replenishment report](../results/timed_certificate_heldout_refill/report.json)

## Results at the calibrated 2.90 ms budget

The fixed 512-draw mutual baseline took a median of 2.916 ms on
RedKitchen with the shared optimized scorer. At the resulting 2.90 ms
budget, skipping greedy clique packing raised held-out pose success from
**37.69% to 43.15%**, a gain of **5.47 percentage points**. Measured median
verification times were 2.836 ms for mutual-neighbor RANSAC and 2.816 ms
for fast certificate screening.

| Method | Successful runs | Pose success | Median verification | 95th percentile |
|---|---:|---:|---:|---:|
| Mutual-neighbor RANSAC | 1,420 / 3,768 | 37.69% | 2.836 ms | 3.050 ms |
| Fixed certificate rejection with packing | 1,447 / 3,768 | 38.40% | 2.816 ms | 3.032 ms |
| Fast certificate screening | 1,626 / 3,768 | 43.15% | 2.816 ms | 3.034 ms |
| Replenished certificate rejection | 1,598 / 3,768 | 42.41% | 2.864 ms | 3.086 ms |

Fast screening recovered 346 baseline failures and lost 140 baseline
successes. The gains ranged from 4.78 to 6.21 points across seeds and
from 3.47 to 8.12 points across the seven scenes. Removing packing
preserved the full ordered triplet stream on 112 held-out fragment pairs
and reduced median seed preparation from 0.757 to 0.367 ms in a separate
timing check. In the timed ablation, fast screening fit a median of
232 hypotheses versus 195 for fixed rejection with packing.

The first 2.90 ms comparison showed why startup overhead matters.
Supported direct sampling returned no pose in 2,577 runs and succeeded in
11.20%. Replenished rejection succeeded in 39.84% versus 35.99% for its
matched mutual-neighbor baseline, at medians of 2.957 and 2.924 ms.
These are separate timed runs with different admitted hypothesis counts.
In the fast-screening comparison, nominal budget overruns occurred in
25.8% of fast runs and 25.2% of mutual runs. The measured medians and
95th percentiles show the timing match achieved by this soft budget.

[Fast-screening report](../results/timed_certificate_heldout_fast_2p9/report.json) ·
[Fast-screening per-pair results](../results/timed_certificate_heldout_fast_2p9/pairs.csv) ·
[Initial 2.90 ms report](../results/timed_certificate_heldout_2p9/report.json)

## Reproduce

Use the held-out descriptor archive and metadata from the
[fragment benchmark](FRAGMENT_BENCHMARK.md). These commands fetch the
development features, measure the fixed-draw anchor, and run the matched
verification budgets. Verification uses the CPU, with the descriptor
matching shared on CUDA.

```powershell
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m scripts.fetch_fragment_subset --metadata $metadata --benchmarks 3DLoMatch --split dev --output data/3DMatch-dev-full.zip --max-pairs-per-scene 0
.\.venv\Scripts\python.exe -m shomei.mutual_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --seeds 42 --output results/timed_certificate_512_calibration
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --output results/timed_certificate_dev
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --samplers certificate_supported certificate_refill --output results/timed_certificate_dev_refill
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --samplers certificate_supported certificate_refill --output results/timed_certificate_dev_2p9
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --samplers certificate_supported --output results/timed_certificate_heldout
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --samplers certificate_refill --output results/timed_certificate_heldout_refill
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --samplers certificate_supported certificate_refill --output results/timed_certificate_heldout_2p9
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --samplers certificate_fast_filter certificate_refill --output results/timed_certificate_heldout_fast_2p9
```

Measured runtimes and the admitted hypothesis counts can vary across
replays of a wall-clock benchmark. The sampler seeds and reference
criteria are fixed.
