# Where the low-overlap verifier loses poses

The [previous benchmark](HYPOTHESIS_RANKING.md) returned 3,425 correct poses
within 2.90 ms in 7,536 trials. We replayed its certificate-compatible proposal
stream offline to see where the remaining 4,111 trials lost the pose. We then
tested two changes on RedKitchen and selected one for the seven evaluation scenes.

## Failure audit

The replay regenerates the same FCGF matches, mutual pool, and seeded triplets.
It uses the recorded number of scored hypotheses to recover the prefix of
valid native fits available to the ranker. A candidate is correct if it is
within 15 degrees and 0.30 m of the reference pose. We also fit all top-choice
matches that fall within 0.10 m of the reference alignment to test how much
support those matches can give when their inlier labels are known.
Reference poses are used only during offline diagnosis and evaluation.

| First applicable outcome among failed trials | RedKitchen | Seven evaluation scenes |
|---|---:|---:|
| A correct candidate was in the scored prefix | 384 | 1,995 |
| A correct candidate appeared later in the same 32,768-draw stream | 64 | 296 |
| No correct candidate appeared, and fitting the reference inliers from top-choice matches worked | 85 | 355 |
| No correct candidate appeared, and that reference-inlier fit failed | 219 | 1,465 |
| **Failed trials** | **752** | **4,111** |

The largest category was selection. The ranker had seen a correct pose in
48.53% of the failed evaluation trials. In 2,257 failed trials fewer than
three mutual matches were within 0.10 m at the reference pose. That threshold
is a diagnostic count. A noisy triplet can still yield a pose within the looser
pose-success tolerance. In 1,080 failures the reference-inlier fit failed
with the top choice and succeeded when the nearest of eight descriptor
candidates was chosen using the reference pose. That gives a measure of
available signal in the candidate lists. It does not measure the accuracy of
a practical matcher.

- [RedKitchen audit](../results/failure_audit_dev/report.json)
- [Evaluation audit](../results/failure_audit_heldout/report.json) and [trial-level results](../results/failure_audit_heldout/trials.csv)

## Development comparison

The geometry check kept up to four candidate poses with different rotations
or translations. It rewarded poses that placed more of 64 additional source
points within 0.15 m of the unpaired target scan. Building the target grid and
checking the points were included in verification time. Both weights reduced
on-time pose success on RedKitchen.

| Geometry check, 1,575 trials | On-time poses | On-time success | Misses |
|---|---:|---:|---:|
| Existing score and 256 matches | 821 | 52.13% | 0 |
| Geometry check, weight 0.75 | 803 | 50.98% | 0 |
| Geometry check, weight 1.50 | 799 | 50.73% | 0 |

The second experiment used the same FCGF features, distance compatibility
checks, residual-weighted score, and adaptive refit with more source queries
against the same 5,000 target points. The 384-match variant kept the original
256-query mutual pool and added 128 matches for scoring and refitting.
The 512-match variant also recomputed the mutual pool over its full
query set. Both changes use the existing feature sample order.

| Wider match input, 1,575 trials | On-time poses | On-time success | Misses |
|---|---:|---:|---:|
| 256 matches and the original mutual pool | 821 | 52.13% | 0 |
| 384 matches and the original mutual pool | 851 | 54.03% | 0 |
| 512 matches and a recomputed mutual pool | 874 | 55.49% | 0 |

We chose the 512-match setting on RedKitchen. Both evaluation passes use
the same 1,256 low-overlap pairs and three proposal seeds as the previous
benchmark, with the 256-match solver alongside it. The 2.90 ms deadline
covers CPU verification. GPU descriptor matching is recorded separately.
The evaluation scenes were reused from previous milestones and inspected
in the offline audit.

- [Additional geometry check](../results/overlap_rank_dev/report.json)
- [Wider match input](../results/wide_rank_dev/report.json)

## Evaluation results

| Timing pass | 256-match control | 512 matches | Additional on-time poses | Max verification with 512 | Misses with 512 |
|---|---:|---:|---:|---:|---:|
| First pass | 1,711 / 3,768 (45.41%) | 1,875 / 3,768 (49.76%) | 164 | 2.857 ms | 0 |
| Replay | 1,715 / 3,768 (45.51%) | 1,866 / 3,768 (49.52%) | 151 | 1.754 ms | 0 |
| Combined | 3,426 / 7,536 (45.46%) | **3,741 / 7,536 (49.64%)** | **315** | **2.857 ms** | **0** |

The wider input gained 623 correct on-time poses and lost 308 against the
concurrent control, with a positive net gain in all seven scenes. It beat
the historical 45.45% result by 316 on-time poses, or 4.19 percentage points.
The control also had zero observed misses.

| Combined timing | 256 matches | 512 matches |
|---|---:|---:|
| Median verification | 1.050 ms | 1.092 ms |
| 99th percentile verification | 1.207 ms | 1.243 ms |
| Median matching | 2.443 ms | 2.647 ms |
| Median matching plus verification | 3.490 ms | 3.735 ms |
| Median scored hypotheses | 628 | 358 |

The 2.90 ms deadline applies to verification, which includes constructing
the compatibility matrix, scoring, and refitting. Matching and feature
loading are outside the verification timer. The two timing passes reuse
the same pairs and seeds, and the zero-miss count describes the measured
trials on this Windows host.

- [First evaluation report](../results/wide_rank_heldout/report.json) and [per-trial measurements](../results/wide_rank_heldout/pairs.csv)
- [Replay report](../results/wide_rank_heldout_replay/report.json) and [per-trial measurements](../results/wide_rank_heldout_replay/pairs.csv)

## Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
$library = '.cache/deadline_native/rigid_batch.dll'
.\.venv\Scripts\python.exe -m shomei.failure_audit --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --trial-csv results/hypothesis_ranking_dev/pairs.csv --native-library $library --output results/failure_audit_dev
.\.venv\Scripts\python.exe -m shomei.failure_audit --metadata $metadata --archive data/3DMatch-heldout-full.zip --split heldout --trial-csv results/hypothesis_ranking_heldout/pairs.csv results/hypothesis_ranking_heldout_replay/pairs.csv --native-library $library --output results/failure_audit_heldout
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_soft_rank native_overlap_rank native_overlap_strong --native-library $library --pause-gc --output results/overlap_rank_dev
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_soft_rank native_support_rank native_dense_rank --native-library $library --pause-gc --output results/wide_rank_dev
foreach ($destination in 'results/wide_rank_heldout', 'results/wide_rank_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_soft_rank native_dense_rank --native-library $library --pause-gc --output $destination
}
```
