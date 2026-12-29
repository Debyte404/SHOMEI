# Scaling the certificate-guided search beyond 512 matches

The [512-match verifier](FAILURE_AUDIT.md) achieved 49.64% on-time pose
success with zero observed 2.90 ms deadline misses. We tested whether
denser matches supply better pose hypotheses before verification runs out of
time.

## On-demand compatibility checks

The previous search builds a pairwise conflict matrix for the mutual-neighbor
pool and uses it to screen batches of triplets. The new search computes the
same distance discrepancies and floating-point tolerance only for the three
pairs in each sampled triplet. It stops checking a triplet when it finds a
conflict. A native batch examines at most 2,048 draws and fits at most 32 poses
before the verifier checks the time again.

The streamed and matrix-based variants use the same seeded proposal stream,
soft inlier score, adaptive refit, and 1.75 ms safety margin. At each width,
all variants use the same FCGF matching against the same 5,000 target points.
The mutual pool is recomputed over the chosen number of queries. Both the
distance checks and the full-map pose scoring count toward verification time.

## Development selection

The RedKitchen split uses 525 pairs and seeds 42, 43, and 44. We selected the
highest on-time success among variants with zero observed misses.

| Query count | Compatibility checks | On-time poses | On-time success | Median scored poses | Max verification | Misses |
|---:|---|---:|---:|---:|---:|---:|
| 512 | Matrix | 880 / 1,575 | 55.87% | 374 | 2.37 ms | 0 |
| 512 | On demand | 896 / 1,575 | 56.89% | 481 | 1.33 ms | 0 |
| 768 | Matrix | 893 / 1,575 | 56.70% | 264 | 1.94 ms | 0 |
| 768 | On demand | 922 / 1,575 | 58.54% | 366 | 1.49 ms | 0 |
| 1,024 | Matrix | 873 / 1,575 | 55.43% | 196 | 2.06 ms | 0 |
| 1,024 | On demand | 933 / 1,575 | 59.24% | 292 | 2.59 ms | 0 |
| 1,536 | On demand | 883 / 1,575 | 56.06% | 209 | 2.96 ms | 1 |

At 1,024 queries, median setup fell from about 0.26 ms to 0.02 ms and the
verifier scored 96 more hypotheses at the median. We selected the 1,024-query
streamed configuration for evaluation. [Development measurements](../results/dense_stream_dev/report.json)

## Evaluation protocol

Both passes use the same 1,256 low-overlap pairs in seven 3DLoMatch scenes and
the same three seeds as the previous milestone. The 512-query matrix control
runs alongside the selected method. A trial succeeds when rotation error
is at most 15 degrees, translation error is at most 0.30 m, and CPU verification
returns within 2.90 ms. GPU matching is recorded separately and feature loading
is outside both timers. The replay uses the same pairs and seeds to measure
run-to-run variation on the Windows host.

## 1,024-match evaluation

| Timing pass | 512-match matrix control | 1,024 matches on demand | On-demand max verification | On-demand misses |
|---|---:|---:|---:|---:|
| First pass | 1,867 / 3,768 (49.55%) | 1,877 / 3,768 (49.81%) | 2.639 ms | 0 |
| Replay | 1,871 / 3,768 (49.65%) | 1,869 / 3,768 (49.60%) | 3.181 ms | 1 |
| Combined | 3,738 / 7,536 (49.60%) | 3,746 / 7,536 (49.71%) | 3.181 ms | 1 |

Doubling the match count gained eight correct on-time poses against the
simultaneous control. Median matching rose from 3.133 ms to 7.920 ms and
median matching plus verification rose from 4.219 ms to 9.100 ms. The replay
miss and matching cost led us to test the two lower widths from development
on the same evaluation scenes.

- [First evaluation](../results/dense_stream_heldout/report.json) and [trial measurements](../results/dense_stream_heldout/pairs.csv)
- [Replay](../results/dense_stream_heldout_replay/report.json) and [trial measurements](../results/dense_stream_heldout_replay/pairs.csv)

## Follow-up at 512 and 768 matches

| Configuration | First pass | Replay | Combined | Max verification | Misses |
|---|---:|---:|---:|---:|---:|
| 512 matches, matrix | 1,865 (49.50%) | 1,859 (49.34%) | 3,724 (49.42%) | 2.037 ms | 0 |
| 512 matches, on demand | 1,871 (49.65%) | 1,879 (49.87%) | 3,750 (49.76%) | 2.401 ms | 0 |
| 768 matches, on demand | **1,910 (50.69%)** | **1,915 (50.82%)** | **3,825 (50.76%)** | **2.481 ms** | **0** |

Each pass contains 3,768 trials. At 768 matches, on-demand screening gained
419 correct on-time poses and lost 318 against the concurrent matrix control.
The net gain of 101 poses is 1.34 percentage points. It also exceeded the
historical 49.64% result by 84 poses, or 1.11 percentage points.

| Median in the follow-up | 512 matches, matrix | 512 matches, on demand | 768 matches, on demand |
|---|---:|---:|---:|
| Setup | 0.211 ms | 0.019 ms | 0.019 ms |
| Verification | 1.097 ms | 1.099 ms | 1.134 ms |
| Matching | 2.659 ms | 2.659 ms | 3.620 ms |
| Matching plus verification | 3.751 ms | 3.761 ms | 4.761 ms |
| Scored hypotheses | 359 | 486 | 367 |

With the same 512 input matches, the on-demand verifier scored 127 additional
hypotheses at the median and yielded 26 more correct on-time poses. At 768,
larger full-map scoring cost absorbed most of the available extra search time.
The measured gain at 768 comes with approximately 1.01 ms of additional
median matching plus verification time.

- [First follow-up](../results/dense_stream_lower_heldout/report.json) and [trial measurements](../results/dense_stream_lower_heldout/pairs.csv)
- [Follow-up replay](../results/dense_stream_lower_heldout_replay/report.json) and [trial measurements](../results/dense_stream_lower_heldout_replay/pairs.csv)

## Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
$library = '.cache/deadline_native/rigid_batch.dll'
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_dense_rank native_stream_dense native_dense_768 native_stream_768 native_dense_1024 native_stream_1024 native_stream_1536 --native-library $library --pause-gc --output results/dense_stream_dev
foreach ($destination in 'results/dense_stream_heldout', 'results/dense_stream_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_dense_rank native_stream_1024 --native-library $library --pause-gc --output $destination
}
foreach ($destination in 'results/dense_stream_lower_heldout', 'results/dense_stream_lower_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_dense_rank native_stream_dense native_stream_768 --native-library $library --pause-gc --output $destination
}
```
