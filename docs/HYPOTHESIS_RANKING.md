# Ranking certificate-guided hypotheses within 2.90 ms

The [native adaptive refit](DEADLINE_REFIT.md) achieved 44.49% on-time
pose success with zero observed deadline misses. The [extended search](EXTENDED_SEARCH.md)
scored more hypotheses with little change in success. This experiment uses
the original fused search to test whether a different score selects better poses.

## Ranking rules

The verifier screens the same mutual-neighbor triplets for pairwise distance
compatibility and scores the surviving transforms on the same 256 tentative
matches. Let `r_i` be the residual in meters at match `i`, `n` the
number of matches within the 0.10 m threshold `epsilon`, and `S` the sum of
`max(0, 1 - r_i^2 / epsilon^2)` across matches. A residual close to the threshold
contributes little to `S`. A residual near zero contributes nearly one vote.

| Method | Primary score |
|---|---|
| `native_fused` | Inlier count `n` |
| `native_soft_rank` | Inlier count plus residual quality `n + S` |
| `native_msac_rank` | Residual quality `S`, equivalent to minimizing truncated squared cost |
| `native_target_rank` | Inlier count plus the number of distinct matched target points among inliers |
| `native_spread_rank` | Inlier count plus the number of occupied 0.40 m source voxels among inliers |

Ties use the lower truncated squared cost. Each method uses its score for
both the seed hypotheses and the adaptive refits. The solver still reports
the ordinary residual-threshold inlier mask. Ranking uses tentative matches
and their residuals. Reference poses are used only to evaluate pose success.

## Development selection

The 525-pair RedKitchen split uses seeds 42, 43, and 44. Every method
has the same 2.90 ms deadline and 1.75 ms safety margin. The selection
criterion is the highest on-time success among methods with zero misses.

| Method | On-time poses | On-time success | Median scored hypotheses | Max verification | Misses |
|---|---:|---:|---:|---:|---:|
| Inlier count | 811 / 1,575 | 51.49% | 589 | 1.798 ms | 0 |
| Count plus residual quality | 823 / 1,575 | 52.25% | 584 | 1.550 ms | 0 |
| Residual quality | 803 / 1,575 | 50.98% | 591 | 1.672 ms | 0 |
| Count plus distinct targets | 810 / 1,575 | 51.43% | 558 | 2.228 ms | 0 |
| Count plus source coverage | 822 / 1,575 | 52.19% | 468 | 1.458 ms | 0 |

Count plus residual quality was selected before evaluation.
[Development report](../results/hypothesis_ranking_dev/report.json)

## Evaluation protocol

Both timing passes use the same 1,256 pairs from seven 3DLoMatch scenes
and the same three proposal seeds. The original `native_fused` rank
runs alongside the selected score in each pass. A trial succeeds if rotation
error is at most 15 degrees, translation error is at most 0.30 m, and
verification returns within 2.90 ms. Verification includes setup, ranking,
and refitting. Feature extraction and matching are outside this budget.
Verification runs on the CPU under Windows with Python's cyclic garbage
collector paused for both methods.

## Evaluation results

| Timing pass | Inlier-count control | Count plus residual quality | Additional on-time poses | Worst verification for selected score | Selected score misses |
|---|---:|---:|---:|---:|---:|
| First pass | 1,676 / 3,768 (44.48%) | 1,716 / 3,768 (45.54%) | 40 | 1.947 ms | 0 |
| Replay | 1,672 / 3,768 (44.37%) | 1,709 / 3,768 (45.36%) | 37 | 1.662 ms | 0 |
| Combined | 3,348 / 7,536 (44.43%) | **3,425 / 7,536 (45.45%)** | **77** | **1.947 ms** | **0** |

The selected score gained 147 correct on-time poses and lost 70 in
matched comparisons. Its net gain was positive in all seven scenes across
the two passes. It beat the historical result of 3,353 / 7,536 (44.49%)
by 72 on-time poses, or 0.96 percentage points. The paired gain was
1.02 percentage points.

Both methods had zero observed misses and a median verification time of
1.061 ms. The worst verification for the paired control took 2.205 ms.
The selected score evaluated a median of 588 hypotheses versus 592 for
the control. The replay measures runtime variation on reused pairs and
seeds. These are measured deadline results for this protocol and host.

- [First evaluation report](../results/hypothesis_ranking_heldout/report.json) and [per-pair measurements](../results/hypothesis_ranking_heldout/pairs.csv)
- [Replay report](../results/hypothesis_ranking_heldout_replay/report.json) and [per-pair measurements](../results/hypothesis_ranking_heldout_replay/pairs.csv)

## Reproduce

Use the cached data and Windows x64 build from the [deadline refit](DEADLINE_REFIT.md).
The compiled scorer needs the current native interface.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_soft_rank native_msac_rank native_target_rank native_spread_rank --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/hypothesis_ranking_dev
foreach ($destination in 'results/hypothesis_ranking_heldout', 'results/hypothesis_ranking_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_soft_rank --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output $destination
}
```
