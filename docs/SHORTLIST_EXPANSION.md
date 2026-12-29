# Keeping more promising alignment candidates

The [three-finalist verifier](REVERSE_FINALIST_RANK.md) reached 50.96%
on-time pose success in 7,536 trials. The earlier replay found a correct
candidate somewhere in 1,595 failed searches and in the three-slot list in
530 of those trials. This milestone tests larger shortlists and another
way for candidates to qualify.

## Shortlist and refit policies

Every method starts with the same 768 forward descriptor matches and
uses on-demand certificate checks to screen seeded triplets. The
unmodified control retains three distinct alignments by the soft forward
score. The first variants widen the same shortlist to eight or twelve
slots and use the same final score. That score checks the top four
descriptor choices for each source point and gives at most one bonus per
point.

The split shortlist reserves four slots for forward scoring and four for
an inexpensive alternate-match score. For candidates that reach 60% of
the best forward score seen so far, the second list checks every sixth
source point against its alternate descriptor choices. The provisional
bonus scales this sample to the full query count. Both lists apply the
same similarity rule within each list. Final selection checks all 768
queries for the retained poses.

The alternate-refit variant uses the same split shortlist. After selecting
a candidate, it assigns each source point to the nearest of its top four
descriptor matches under that pose. It makes one weighted rigid fit on
these assignments. The weights favor tighter residuals and give
alternate assignments 75% of the base weight of original assignments.
The verifier accepts the fit only if it passes the same final ranking
check before the work cutoff. The reported inlier mask uses the original
forward matches for comparison with the control.

## Development comparison

All runs use 525 RedKitchen pairs, seeds 42, 43, and 44, a 2.90 ms
verification deadline, and a 1.75 ms safety margin. The variants reserve
0.28–0.38 ms for finalist scoring and refitting before the internal work cutoff.

| Policy | Correct on time | On-time success | Median scored hypotheses | Max verification | Misses |
|---|---:|---:|---:|---:|---:|
| Three forward slots | 898 / 1,575 | 57.02% | 334 | 2.10 ms | 0 |
| Eight forward slots | 922 / 1,575 | 58.54% | 315 | 2.15 ms | 0 |
| Twelve forward slots | 925 / 1,575 | 58.73% | 293 | 1.57 ms | 0 |
| Four forward and four alternate slots | 914 / 1,575 | 58.03% | 292 | 1.86 ms | 0 |
| Split shortlist with alternate refit | 936 / 1,575 | 59.43% | 291 | 1.44 ms | 0 |

The best wide shortlist and the best split shortlist advanced to
evaluation. [Development report](../results/shortlist_expansion_dev/report.json)

## Evaluation protocol

The goal is 53% on-time success with zero observed verification misses.
Both passes reuse the 1,256 evaluation pairs and three seeds from the
previous milestone. The three-slot control runs alongside the candidates
with interleaved method order. A pose counts if its rotation and
translation errors are at most 15 degrees and 0.30 m and verification
finishes within 2.90 ms. Matching time is recorded separately and
feature loading is outside both timers.

## Shortlist width audit

The audit replays the prior top-four experiment's recorded proposal prefixes
and applies the same forward score with different shortlist capacities.
Among its 3,696 failures, 1,566 searches scored a correct raw pose.
A three-slot shortlist retained a correct pose in 506 of the failures.
Twelve slots retained one in 936. These counts measure the poses available for
selection before any refit. Reference poses are used only for the replay.
[Audit summary](../results/shortlist_width_audit/report.json) and [trial measurements](../results/shortlist_width_audit/trials.csv)

## First evaluation

| Policy | First pass | Replay | Combined | Worst verification | Misses |
|---|---:|---:|---:|---:|---:|
| Three forward slots | 1,871 (49.65%) | 1,876 (49.79%) | 3,747 / 7,536 (49.72%) | 2.951 ms | 1 |
| Twelve forward slots | 1,953 (51.83%) | 1,926 (51.11%) | 3,879 / 7,536 (51.47%) | 2.189 ms | 0 |
| Split shortlist with alternate refit | 1,961 (52.04%) | 1,967 (52.20%) | **3,928 / 7,536 (52.12%)** | **2.001 ms** | **0** |

The split shortlist gained 181 on-time poses over the control in this set
of runs and gained 88 over the historical 50.96% result. The historical
control scored a median of 353 poses in its first pass. The control in this
milestone scored a median of 335 in its first pass under the same deadline.
The paired and historical comparisons are reported separately.

- [First pass](../results/shortlist_expansion_heldout/report.json) and [trial measurements](../results/shortlist_expansion_heldout/pairs.csv)
- [Replay](../results/shortlist_expansion_heldout_replay/report.json) and [trial measurements](../results/shortlist_expansion_heldout_replay/pairs.csv)

## Refit follow-up

The split shortlist's single refit finished in about 1.05 ms at the
median. A follow-up compared using the spare time for additional draws,
increasing the split to six slots per score, and trying an alternate
refit on a second distinct candidate when enough time remained.

| RedKitchen method | Correct on time | On-time success | Median scored hypotheses | Max verification | Misses |
|---|---:|---:|---:|---:|---:|
| Three forward slots | 897 / 1,575 | 56.95% | 328 | 2.54 ms | 0 |
| Four slots per score, one alternate refit | 936 / 1,575 | 59.43% | 283 | 2.48 ms | 0 |
| Four slots per score, smaller refit reserve | 933 / 1,575 | 59.24% | 316 | 1.76 ms | 0 |
| Six slots per score, one alternate refit | 945 / 1,575 | 60.00% | 276 | 2.86 ms | 0 |
| Four slots per score, up to two alternate refits | 944 / 1,575 | 59.94% | 278 | 2.62 ms | 0 |

The two highest-scoring challengers advanced. They kept the 1.75 ms
safety margin and ran alongside the single-refit winner and the original
three-slot control. This follow-up reused the same seven evaluation scenes
after inspecting the first evaluation.
[Refit development report](../results/shortlist_refit_followup_dev/report.json)

| Follow-up policy | First pass | Replay | Combined | Worst verification | Misses |
|---|---:|---:|---:|---:|---:|
| Three forward slots | 1,871 (49.65%) | 1,867 (49.55%) | 3,738 / 7,536 (49.60%) | 2.894 ms | 0 |
| Four slots per score, one alternate refit | 1,960 (52.02%) | 1,954 (51.86%) | 3,914 / 7,536 (51.94%) | 3.426 ms | 2 |
| Six slots per score, one alternate refit | **1,961 (52.04%)** | **1,961 (52.04%)** | **3,922 / 7,536 (52.04%)** | **2.701 ms** | **0** |
| Four slots per score, up to two alternate refits | 1,952 (51.80%) | 1,956 (51.91%) | 3,908 / 7,536 (51.86%) | 2.774 ms | 0 |

The six-plus-six shortlist gained 300 on-time poses and lost 116 relative
to its paired control. It beat the historical best by 82 poses, or
1.09 percentage points. Median verification was 1.048 ms. Median
matching plus verification was 4.794 ms versus 4.920 ms for the paired
control. It fell 73 on-time poses short of the 53% target.

The four-plus-four result of 52.12% had zero misses in the first evaluation.
That policy missed twice in the follow-up. Six-plus-six with one alternate
refit had zero observed misses in both of its evaluation passes.

- [Follow-up first pass](../results/shortlist_refit_followup_heldout/report.json) and [trial measurements](../results/shortlist_refit_followup_heldout/pairs.csv)
- [Follow-up replay](../results/shortlist_refit_followup_heldout_replay/report.json) and [trial measurements](../results/shortlist_refit_followup_heldout_replay/pairs.csv)

## Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$metadata = "data/overlap-predator/OverlapPredator-$revision/configs/benchmarks"
$library = '.cache/deadline_native/rigid_batch.dll'
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_alternate4 native_shortlist8 native_shortlist12 native_shortlist_split native_shortlist_refit --native-library $library --pause-gc --output results/shortlist_expansion_dev
foreach ($destination in 'results/shortlist_expansion_heldout', 'results/shortlist_expansion_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_alternate4 native_shortlist12 native_shortlist_refit --native-library $library --pause-gc --output $destination
}
.\.venv\Scripts\python.exe -m shomei.failure_audit --metadata $metadata --archive data/3DMatch-heldout-full.zip --split heldout --method native_alternate4 --queries 768 --shortlist-size 3 --compare-shortlist-size 12 --trial-csv results/finalist_evidence_heldout/pairs.csv results/finalist_evidence_heldout_replay/pairs.csv --native-library $library --output results/shortlist_width_audit
.\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --archive data/3DMatch-dev-full.zip --split dev --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_alternate4 native_shortlist_refit native_shortlist_refit_fast native_shortlist_refit_large native_shortlist_refit_pair --native-library $library --pause-gc --output results/shortlist_refit_followup_dev
foreach ($destination in 'results/shortlist_refit_followup_heldout', 'results/shortlist_refit_followup_heldout_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --bounded-samplers native_alternate4 native_shortlist_refit native_shortlist_refit_large native_shortlist_refit_pair --native-library $library --pause-gc --output $destination
}
```
