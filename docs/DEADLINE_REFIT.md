# Reducing deadline misses in adaptive certificate refitting

The [previous adaptive milestone](ADAPTIVE_RANSAC.md) achieved 44.00%
on-time pose success, with 14 late verifications in 7,536 runs. This
milestone uses the same 2.90 ms verification budget, 0.10 m inlier
tolerance, pose criterion, FCGF correspondence maps and proposal seeds.

## Bounded work

The conflict matrix uses a fused squared norm. The hypothesis scorer reuses
one matrix multiplication across the rotation batch. Both use double
precision and retain the previous geometric cutoff and consensus ranking.
The bounded verifier prepares 2,048 raw proposal draws at a time and fits
at most 32 triplets per batch. It admits results only before an internal
work cutoff. It skips further work when the remaining time is too short
and retains the best already verified pose.

The final refit checks at most 64 nearby nonmutual candidates against up
to 24 verified mutual anchors. It fits the ordinary inliers and the
certificate-screened neighborhood in one batched decomposition. A robust
variant also fits the screened neighborhood with smaller weights on
matches farther from the incumbent. All refined poses enter the same
full-map consensus comparison.

The optional native scorer uses the planar covariance of a three-point
sample. The two triangles define right-handed frames, and the covariance
trace and skew determine the least-squares rotation within their planes.
It rejects rank-deficient seeds and scores all tentative matches in the
same function call. The multi-point refit still uses the reference SVD
solver. On 90 fixed trial batches the native and NumPy scorers agreed on
the number of valid hypotheses and the winning consensus mask. The native
kernel increased throughput enough to leave more time unused near the
deadline.

The deferred-scoring variant keeps each batch's winning pose and rank in
the native result buffer. It constructs the full inlier mask only for
the best pose after the search. This avoids a redundant NumPy scoring
pass after every native call and makes a 1.75 ms safety margin practical.

The benchmark suspends cyclic garbage collection in the benchmark process.
The clock still measures wall time and includes proposal preparation,
search and the final fit. Windows can interrupt work even with a reserve.
The benchmark reports the observed maximum and counts every overrun as
a failure, regardless of the resulting pose.

## Protocol

Use RedKitchen for development. Select the policy and timing margin from
development measurements, then compare with the previous certified refit
and ordinary screening on 1,256 pairs in the same seven evaluation scenes,
with three RANSAC seeds per pair. Compare on-time success and actual
deadline misses. Verify a frozen configuration again to check whether
the measured timing improvement persists.

The first bounded NumPy version used a 0.60 ms safety margin. The native
kernel made a 1.35 ms margin practical. It took 30.9 μs for a 32-triplet
microbenchmark versus 161.9 μs for NumPy on this host. RedKitchen selected
the native robust refit with 827 correct on-time results out of 1,575,
zero missed deadlines, and 1.779 ms maximum verification.

## Held-out results

The bounded NumPy refit reduced late results from 78 to six against its
paired previous-refit control. It reached 43.79% on-time success. In five
of its six late results, one search batch alone took at least 1.21 ms,
compared with a 0.19 ms median for the slowest batch in each verification.
That pointed to the search kernel as the next place to create headroom.

| Method in the native comparison | On-time success | Median verification | Maximum verification | Late runs |
|---|---:|---:|---:|---:|
| Previous certified refit | 44.19% | 2.428 ms | 4.136 ms | 6 |
| Native filter | 44.19% | 1.483 ms | 2.279 ms | 0 |
| Native robust adaptive refit | 44.67% | 1.441 ms | 2.395 ms | 0 |

There were 3,768 verifications per method, drawn from 1,256 pairs in seven
scenes with three seeds per pair. The native robust refit completed a
median of 739 triplet hypotheses, compared with 336 for the previous refit
in the same run.

The first native replay returned 44.29% on-time success and missed two
deadlines. The largest search batch on each missed call took less than
0.04 ms. The delay had moved outside the triplet kernel. Deferring pose
materialization reduced RedKitchen median verification to 1.043 ms and
its maximum to 1.456 ms, with zero misses and 51.81% on-time success.
The final evaluation uses that fixed 1.75 ms margin.

### Deferred-scoring comparison

The first full pass returned 1,677 correct poses within the deadline
out of 3,768 verifications (44.51%), with zero misses. Its median was
1.046 ms and its maximum was 1.612 ms. The refit scored a median of 649
triplet hypotheses versus 336 for the previous certified refit in the
same pass.

The frozen replay returned 1,676 correct poses (44.48%) with zero
misses. Its maximum verification time was 2.002 ms.

| Method across both passes | On-time correct poses | On-time success | Median verification | Maximum verification | Late runs |
|---|---:|---:|---:|---:|---:|
| Previous certified refit with the shared NumPy improvements | 3,323 / 7,536 | 44.10% | 2.428 ms | 7.028 ms | 20 |
| Native filter | 3,323 / 7,536 | 44.10% | 1.082 ms | 1.807 ms | 0 |
| Deferred-scoring adaptive refit | 3,353 / 7,536 | **44.49%** | **1.047 ms** | **2.002 ms** | **0** |

The refit added 30 on-time successes over each paired control.
It also exceeded the previous milestone's 44.00% by 0.49 percentage
points. The two timing passes reused the same 1,256 pairs and three
proposal seeds. The zero observed miss count describes these runs on
this host with the specified benchmark settings.

- [Bounded NumPy result](../results/deadline_refit_heldout/report.json)
- [Native development result](../results/deadline_refit_dev_native/report.json)
- [Native held-out result](../results/deadline_refit_heldout_native/report.json)
- [Native per-pair wall times](../results/deadline_refit_heldout_native/pairs.csv)
- [Native replay result](../results/deadline_refit_heldout_native_replay/report.json)
- [Deferred-scoring development result](../results/deadline_refit_dev_fused/report.json)
- [Deferred-scoring evaluation](../results/deadline_refit_heldout_fused/report.json)
- [Deferred-scoring per-pair wall times](../results/deadline_refit_heldout_fused/pairs.csv)
- [Deferred-scoring replay](../results/deadline_refit_heldout_fused_replay/report.json)
- [Replay per-pair wall times](../results/deadline_refit_heldout_fused_replay/pairs.csv)

## Reproduce

Use the cached 3DMatch archives and metadata from the [timed benchmark](TIMED_RANSAC.md).
The native sampler is optional and the NumPy controls run through the same
benchmark entry point. The build script uses the installed Visual Studio x64
C++ Build Tools.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.35 --bounded-samplers native_refit native_robust --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/deadline_refit_dev_native
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.35 --bounded-samplers native_robust --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/deadline_refit_heldout_native
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/deadline_refit_heldout_fused
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/deadline_refit_heldout_fused_replay
```
