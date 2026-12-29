# Choosing among the three leading alignments

The [768-match verifier](DENSE_STREAM_SEARCH.md) reached 50.76% on-time pose
success across 7,536 low-overlap trials. This milestone measures how much
room remains in the final selection at the same 2.90 ms verification deadline.

## The shortlist audit

The offline replay reconstructs each recorded search prefix. It keeps up
to three candidates using the existing soft inlier score. Candidates compete
for the same slot when their translations are less than 0.20 m apart and
their relative rotation is about 13 degrees or less. A candidate passes if
its rotation error is at most 15 degrees and its translation error is at
most 0.30 m. These reference-based checks run only during the audit.

| Split | Failed trials | Correct seed anywhere in recorded prefix | Correct seed in three-candidate shortlist |
|---|---:|---:|---:|
| RedKitchen | 653 | 297 | 105 |
| Seven evaluation scenes | 3,711 | 1,595 | 530 |

The shortlist kept a correct seed in 14.28% of failed evaluation trials.
Converting all 530 while preserving all 3,825 original successes would
yield 57.79%. This is a tally of available seeds in the recorded search,
so it does not account for runtime changes or poses that a refit might
successfully correct. The shortlist also included a correct raw seed in 3,746
of the 3,825 trials that eventually succeeded.

- [RedKitchen audit](../results/top3_audit_dev/report.json)
- [Evaluation audit](../results/top3_audit_heldout/report.json) and [per-trial results](../results/top3_audit_heldout/trials.csv)

## Reverse-direction evidence

The original matcher finds each source point's best target descriptor. It
already calculates the best source descriptor for each target to identify
mutual matches. The reranker reuses that reverse lookup and retains up to 256
high-similarity pairs that were absent from the forward map, with at most one
reverse-only pair per source point. Matching and preparing this extra list
are timed separately from verification.

The same 768 forward matches generate the triplets and ordinary soft inlier
score. Each finalist gets a bonus for its fit to the reverse-only pairs.
The same combined score compares the selected candidate with its forward
refit. The extra scoring runs inside the verification deadline.

## Alternative descriptor matches

The matcher already computes up to eight descriptor choices for every
source point. The alternate-choice reranker checks up to the top two or
top four. Each source point can add only the improvement over its
original match. A point that already aligns exactly contributes no bonus,
and several nearby alternatives still contribute at most one bonus.
The reranker weights this improvement by 0.75 and keeps the same
forward-only proposal search and refit.

## Development selection

The first reverse-only experiment scored the extra matches in NumPy and
reserved 0.32 ms before the search cutoff for final selection and refitting.
It achieved 58.48% on-time success at weight 1.25 and 57.78% at weight 2.50,
versus 58.60% for the control. All three variants had zero misses.
[Initial reverse-only comparison](../results/reverse_rank_dev/report.json)

The final development comparison used the native scoring kernel for all
finalist bonuses and a 0.28 ms refit reserve for the new methods. The control
kept its original 0.25 ms reserve. Every method kept the 1.75 ms safety margin.

| RedKitchen method | On-time poses | On-time success | Misses |
|---|---:|---:|---:|
| Existing 768-match verifier | 910 / 1,575 | 57.78% | 1 |
| Reverse-only bonus, weight 1.25 | 928 / 1,575 | 58.92% | 0 |
| Reverse-only bonus, weight 2.50 | 914 / 1,575 | 58.03% | 1 |
| Top two descriptor choices | 915 / 1,575 | 58.10% | 0 |
| Top four descriptor choices | 932 / 1,575 | 59.17% | 0 |

The top-four method and the lower-weight reverse-only method advanced to
evaluation. [Native finalist development report](../results/finalist_evidence_dev/report.json)

## Evaluation protocol

The evaluation pairs and proposal seeds are the same as in the previous
milestone. Every timing pass includes all three methods. A result counts
only if its angular error is at most 15 degrees, translation error is at
most 0.30 m, and verification returns within 2.90 ms. The 2.90 ms deadline
applies to verification, while descriptor matching is timed separately.
The replay reuses the same evaluation pairs and seeds under Windows.

## Evaluation results

| Method | First pass | Replay | Combined | Worst verification | Misses |
|---|---:|---:|---:|---:|---:|
| Existing 768-match verifier | 1,899 (50.40%) | 1,903 (50.50%) | 3,802 / 7,536 (50.45%) | 2.436 ms | 0 |
| Reverse-only bonus | 1,910 (50.69%) | 1,918 (50.90%) | 3,828 / 7,536 (50.80%) | 3.072 ms | 1 |
| Top four descriptor choices | **1,917 (50.88%)** | **1,923 (51.04%)** | **3,840 / 7,536 (50.96%)** | **2.077 ms** | **0** |

The top-four score gained 224 on-time poses and lost 186 against the
concurrent control. The net gain of 38 correct poses is 0.50 percentage
points. It exceeded the historical 50.76% result by 15 on-time poses
and remained below the 53% milestone target. The reverse-only bonus gained
26 poses against the concurrent control and missed one deadline.

| Median timing | Existing 768-match verifier | Reverse-only bonus | Top four descriptor choices |
|---|---:|---:|---:|
| Verification | 1.147 ms | 1.151 ms | 1.165 ms |
| Matching | 5.508 ms | 6.103 ms | 5.534 ms |
| Matching plus verification | 6.662 ms | 7.263 ms | 6.704 ms |

- [First evaluation report](../results/finalist_evidence_heldout/report.json) and [per-trial measurements](../results/finalist_evidence_heldout/pairs.csv)
- [Replay report](../results/finalist_evidence_heldout_replay/report.json) and [per-trial measurements](../results/finalist_evidence_heldout_replay/pairs.csv)

## Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
$library = '.cache/deadline_native/rigid_batch.dll'
.\.venv\Scripts\python.exe -m shomei.failure_audit --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --method native_stream_768 --queries 768 --shortlist-size 3 --trial-csv results/dense_stream_dev/pairs.csv --native-library $library --output results/top3_audit_dev
.\.venv\Scripts\python.exe -m shomei.failure_audit --metadata $metadata --archive data/3DMatch-heldout-full.zip --split heldout --method native_stream_768 --queries 768 --shortlist-size 3 --trial-csv results/dense_stream_lower_heldout/pairs.csv results/dense_stream_lower_heldout_replay/pairs.csv --native-library $library --output results/top3_audit_heldout
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_stream_768 native_reverse_rank native_reverse_strong native_alternate2 native_alternate4 --native-library $library --pause-gc --output results/finalist_evidence_dev
foreach ($destination in 'results/finalist_evidence_heldout', 'results/finalist_evidence_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_stream_768 native_reverse_rank native_alternate4 --native-library $library --pause-gc --output $destination
}
```
