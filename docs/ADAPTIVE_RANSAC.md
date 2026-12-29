# Adaptive certificate sampling under 2.90 ms

This experiment tests whether early rigid-pose estimates can help choose
later certificate-compatible seeds under the verification budget from the
[matched-runtime benchmark](TIMED_RANSAC.md).

## Method

Build the same distance-conflict matrix as fast certificate screening.
Verify at least 32 uniformly drawn, compatible hypotheses before using
feedback. When the current best pose supports at least three mutual-neighbor
matches, use those matches as possible anchors for new triplets. The
one-anchor variant draws one vertex from this set. The mixed variant draws
two anchors for half its guided proposals. Remaining vertices come from the
complete mutual-neighbor pool. A new incumbent clears any unused proposals
conditioned on the previous one.

The mutual-support variants rank guidance hypotheses by their verified
mutual-neighbor support. They require at least four anchors and devote
one quarter of the batch to guidance until the anchor set reaches eight
matches. One variant also fits a local pose to the verified mutual matches
when a new anchor set appears and sufficient verification time remains.
Both variants still select the returned pose by full-map consensus.

The conditioned sampler draws an anchor edge and then looks up its common
neighbors in the certificate graph. It draws two compatible completions and
keeps the one with smaller edge-length distortion relative to the shortest
edge, using a 0.10 m denominator floor. The unguided stream interleaves this
edge-length ordering with the original order. Two development variants
distinguish deriving anchors from the best full-map pose and deriving
them from the pose with highest verified mutual-neighbor support.

A weighted variant gives verified mutual neighbors three times the consensus
and refinement weight of other matches. The same weights break consensus ties
by truncated residual cost. Its fixed-order control uses the same scores and
leaves the seed stream unguided.

The descriptor-based variant draws an anchor from the strongest third
of mutual descriptor margins before there are four verified anchors.
Once a pose supplies that support, two thirds of its guided proposals draw
the anchor from the verified set and one third continue using descriptor
margins. The fixed descriptor control keeps using the strongest third
throughout the search.

Reordering prioritizes up to one third of the next batch from triplets
that already passed screening. It favors seeds with verified anchors
or seeds that contain a match conflicting with most of the current
anchors. The latter tests alternatives to the incumbent.

Pool expansion reserves up to one third of each batch for seeds with
two verified mutual neighbors and one nonmutual match within 1.5 times
the inlier tolerance of the incumbent estimate. Each such seed still
has to pass all three certificate checks. One variant also tries a
local fit to the expanded inlier neighborhood, scored on the complete map.

A refit-only variant leaves the ordinary fast triplet search in place. It
adapts the final correspondence sample to the incumbent pose, then includes
a near nonmutual match only if it passes the distance check against every
verified mutual anchor. It tests one fit to that neighborhood when enough
time remains and retains it only if full-map consensus improves.

Each batch reserves at least half its positions for unguided exploration
whenever that stream has available seeds. The sampler screens every guided
triplet against the same certificate edges as the uniform sampler and
fits each unordered triplet once. Fixed-order certificate screening and
uniform screening with deduplication expose the separate effects of
certificate use and duplicate removal. All methods retain the same
full-map consensus scoring and final refinement.

## Deadline and protocol

Time starts before seed preparation. Use initial batches of at most 16
and later batches of at most 32 fits, with a conservative estimate from
the preceding batch to size the next one. Reserve 0.45 ms for refinement
and timing variation. Use 0.55 ms for reordering and expansion and 0.65 ms for
the certified refit. A batch completed past the search cutoff contributes
no hypotheses to the estimate. The primary endpoint counts a successful
pose only if measured verification, including refinement, finishes within
2.90 ms. Report deadline misses separately. The host's desktop scheduler
can interrupt native computation, so recorded deadline misses count as
failures even when the eventual pose is accurate.

Use the 525 RedKitchen 3DLoMatch pairs to choose a sampling policy. Select
by on-time success. Test with the same descriptors, feature seed and pose
criterion as the preceding milestone on the other seven 3DLoMatch scenes.
Report paired results for each of the three RANSAC seeds.

The refit took 2.441 ms median on RedKitchen versus 2.326 ms for
ordinary fast screening. Its evaluation includes a fixed-order control
with 0.11 ms more search time, calibrated from that difference, as well
as fixed screening with the same original search time.

## Intermediate results

| Evaluation | Adaptive on-time success | Paired fixed-screening success | Adaptive median |
|---|---:|---:|---:|
| Guide by mutual support | 43.31% | 43.71% | 2.539 ms |
| Descriptor-guided anchors | 40.87% | 41.72% | 2.585 ms |
| Expand the pool | 43.68% | 43.84% | 2.436 ms |
| Expand the pool and refit | 43.66% | 43.84% | 2.435 ms |

Each row includes all 1,256 pairs and three seeds. The controls ran
alongside their own variants because elapsed time can change the number of
admitted hypotheses. Triangle completion, weighted scoring, and reordering
also ran on RedKitchen. Their development results were close to or below
fixed screening. Expansion with local refitting improved RedKitchen from
50.79% to 52.13%. The certified refit improved RedKitchen from 50.98% to
51.94%.

- [Mutual support report](../results/adaptive_certificate_heldout/report.json)
- [Descriptor-guided report](../results/adaptive_certificate_heldout_confidence/report.json)
- [Expansion report](../results/adaptive_certificate_heldout_expanded/report.json)
- [Certified-refit development report](../results/adaptive_certificate_dev_refit/report.json)

## Certified refit at matched runtime

| Method | On-time correct poses | On-time success | Median verification | 99th percentile | Late runs |
|---|---:|---:|---:|---:|---:|
| Mutual-neighbor RANSAC | 1,436 / 3,768 | 38.11% | 2.335 ms | 2.546 ms | 13 |
| Fixed certificate screening | 1,644 / 3,768 | 43.63% | 2.325 ms | 2.495 ms | 6 |
| Fixed screening with matched time | 1,637 / 3,768 | 43.44% | 2.435 ms | 2.635 ms | 12 |
| Adaptive certified refit | 1,657 / 3,768 | 43.98% | 2.435 ms | 2.668 ms | 7 |

The refit added 20 correct on-time results over the matched-time
control in the first run, a gain of 0.53 percentage points. A replay of
the frozen settings produced 1,659 adaptive successes versus 1,652 for
matched fixed screening, a gain of 0.19 points. Median verification was
2.434 ms for both in the replay.

Across the two runs, the adaptive refit achieved **44.00%** on-time
success versus **43.64%** for matched fixed screening. The pooled
gain was **0.36 percentage points**, or 27 additional on-time successes
over 7,536 runs. The two runs reused the same 1,256 fragment pairs and
three proposal seeds. The gains varied by scene and seed. The adaptive
method finished within 2.90 ms on 7,522 runs. Its 14 late runs count as
failures, and its worst observed runtime was 4.54 ms.

[Held-out report](../results/adaptive_certificate_heldout_refit/report.json) ·
[Per-pair results](../results/adaptive_certificate_heldout_refit/pairs.csv) ·
[Replay report](../results/adaptive_certificate_heldout_refit_replay/report.json) ·
[Replay per-pair results](../results/adaptive_certificate_heldout_refit_replay/pairs.csv)

## Reproduce

Use the descriptors and metadata from the [timed benchmark](TIMED_RANSAC.md).
The final adaptive comparison uses identical feature and proposal seeds
for each policy.

```powershell
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --adaptive-samplers certificate_refit --output results/adaptive_certificate_dev_refit
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --matched-fast-ms 0.11 --adaptive-samplers certificate_refit --output results/adaptive_certificate_heldout_refit
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --matched-fast-ms 0.11 --adaptive-samplers certificate_refit --output results/adaptive_certificate_heldout_refit_replay
```
