# Testing more certified hypotheses within 2.90 ms

The [previous refit](DEADLINE_REFIT.md) reached 44.49% on-time pose
success and zero observed misses in 7,536 verifications. This milestone
asks whether evaluating more certificate-compatible hypotheses can raise
that success rate while keeping the observed miss count at zero.

## Proposal search

The previous native solver took prepared triplets from NumPy. The new
native loop reads the same seeded stream of uniform draws, applies the
existing residual conflict matrix, and immediately fits and scores each
passing triplet. It retains the logical draw cursor across calls and
keeps the same full-map consensus score and adaptive refit. A call
examines at most 2,048 raw draws and fits at most 32 hypotheses.

The unique-triplet variant stores a bit for each unordered triple in the
mutual-neighbor pool. It skips later permutations of a triple so the
available fits can cover more distinct seeds. The bitset uses the rank
of the sorted three-vertex set. The stream can extend to 65,536 draws
under the same wall-time cutoff, with the original 32,768-draw stream as
its prefix. The previous native refit runs alongside both variants.

The checkpoint variant keeps the leading pose when the search first
crosses 512 scored hypotheses. If that pose and the final winner have
different consensus masks, the verifier can refit both in the same
weighted solve. This tests whether later proposals help when earlier
candidates still get a chance to improve during refinement. The extra
refit only runs if the internal work window has enough time remaining.

## Evaluation

Use 525 RedKitchen pairs to compare ordinary streamed and unique-triplet
search. Start with the previous 1.75 ms safety margin. Select the
development variant by on-time pose success among variants with no
observed deadline misses, then freeze it for the seven evaluation
scenes. Each timing pass uses the same 1,256 pairs and three proposal
seeds as the preceding milestone. Verification includes screening,
fitting, scoring, and the adaptive refit. Correct results after 2.90 ms
count as failures. Timing is measured on the same Windows host with the
benchmark's cyclic garbage collection suspended during the run.

### Development selection

| Policy and safety margin | On-time success | Median scored hypotheses | Maximum verification | Late runs |
|---|---:|---:|---:|---:|
| Previous native refit, 1.75 ms | 51.94% | 559 | 2.602 ms | 0 |
| Streamed search, 1.75 ms | 52.19% | 731 | 1.628 ms | 0 |
| Unique-triplet search, 1.75 ms | 52.19% | 663 | 2.305 ms | 0 |
| Streamed search, 1.60 ms | 52.57% | 917 | 1.547 ms | 0 |
| Unique-triplet search, 1.60 ms | 52.51% | 823 | 3.301 ms | 1 |

Each row covers 1,575 RedKitchen verifications. The paired evaluation
uses streamed search with a 1.60 ms margin and preserves the previous
native refit's 1.75 ms margin for the control.

The checkpoint follow-up uses the original 1.75 ms margin. On RedKitchen
it achieved 52.44% on-time success, with a median of 669 scored
hypotheses and no misses. The unique-triplet comparator achieved 52.76%
with one miss. Both advance to evaluation with their settings fixed.

- [Development comparison at 1.75 ms](../results/extended_hypotheses_dev/report.json)
- [Development comparison at 1.60 ms](../results/extended_hypotheses_dev_1p60/report.json)
- [Checkpoint development comparison](../results/extended_hypotheses_dev_checkpoint/report.json)

## Initial evaluation

Streamed search scored a median of 904 and 923 hypotheses in its two
passes, versus 597 and 609 for the paired previous refit. It returned
3,340 correct on-time poses out of 7,536 (44.32%), down from 3,349
(44.44%) for the paired control. The first pass had no misses and the
replay had one. Its worst verification took 3.041 ms.

- [Streamed evaluation](../results/extended_hypotheses_heldout/report.json)
- [Streamed replay](../results/extended_hypotheses_heldout_replay/report.json)

## Checkpoint and unique-triplet results

| Method across both timing passes | Median hypotheses scored | On-time correct poses | On-time success | Maximum verification | Late runs |
|---|---:|---:|---:|---:|---:|
| Paired previous refit | 629 | 3,357 / 7,536 | 44.55% | 2.030 ms | 0 |
| Unique-triplet search | 735 | 3,334 / 7,536 | 44.24% | 2.615 ms | 0 |
| Checkpoint refit | 686 | 3,354 / 7,536 | 44.51% | 2.575 ms | 0 |

The checkpoint added one on-time success over the [historical
44.49% result](DEADLINE_REFIT.md) and finished three successes below its
paired control. It scored 57 additional hypotheses at the median and
used less median wall time (0.979 ms versus 1.050 ms). The extended
search preserved zero observed misses with the conservative margin.
These comparisons on the same 1,256 pairs and three seeds provide no
clear pose-success gain from additional hypotheses.

- [Checkpoint and unique-triplet evaluation](../results/extended_hypotheses_heldout_checkpoint/report.json)
- [Evaluation per-pair results](../results/extended_hypotheses_heldout_checkpoint/pairs.csv)
- [Checkpoint and unique-triplet replay](../results/extended_hypotheses_heldout_checkpoint_replay/report.json)
- [Replay per-pair results](../results/extended_hypotheses_heldout_checkpoint_replay/pairs.csv)

## Reproduce

Use the cached datasets and Windows x64 build from the
[deadline refit](DEADLINE_REFIT.md). Rebuild the library to load the
new native proposal interface.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_stream native_unique --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_dev
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.60 --bounded-samplers native_stream native_unique --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_dev_1p60
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.60 --fused-tail-margin-ms 1.75 --bounded-samplers native_fused native_stream --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_heldout
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.60 --fused-tail-margin-ms 1.75 --bounded-samplers native_fused native_stream --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_heldout_replay
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_unique native_checkpoint --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_dev_checkpoint
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_unique native_checkpoint --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_heldout_checkpoint
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_fused native_unique native_checkpoint --native-library .cache/deadline_native/rigid_batch.dll --pause-gc --output results/extended_hypotheses_heldout_checkpoint_replay
```
