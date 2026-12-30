# EVIDENCE - measured results for SHOMEI

This is the central evidence record for the SHOMEI paper and the follow-up
studies. Every number in [CLAIMS.md](CLAIMS.md) points to a section here.
The detailed experiment documents remain the authority for protocol and
interpretation; this file gives the current position, the result files, and the
commands that check the records.

The machine for the recorded runs is an Intel Core i7-14650HX with an NVIDIA
RTX 4060 Laptop GPU, Windows x64, Python 3.12, NumPy 2.5.5, PyTorch 2.10.0 with
CUDA 13.0, and a C11 library compiled with MSVC `/O2 /fp:precise`. The follow-up
external baseline also uses Open3D 0.20.0. The Lean development uses Lean
4.37.0-rc2 and Mathlib v4.37.0-rc2. The timed FCGF reports record the GPU,
NumPy and PyTorch build. The CPU, operating system and interpreter are host
details. The native flags come from the
[build script](../scripts/build_deadline_native.ps1).

Read [CRITIQUE.md](CRITIQUE.md) before using the headline numbers: it records
the assumptions, the things the experiments do not establish, and the open
falsifiers.

## 0. Current position

### 0.1 What is supported

- The distance-conflict certificate is proved in exact real arithmetic and
  machine-checked in Lean 4 (`lean/`). On 7,119 candidate maps, 0 reference or
  fitted inlier counts exceeded the clique bound.
- On the reused seven-scene 3DLoMatch split, screening raises the fraction of
  trials generating a correct pose at a 256-fit cap from 52.97% to 70.20% and
  raises on-time success in the matched native timing experiment from 42.06% to
  50.85% at the same twelve-slot retention.
- Twelve forward slots retain a correct option in 235 trials where three
  slots lose every correct option. The reranker picks one in just 19 of
  those trials. Across the whole study the post-refit gain is 12 net successes.
  The split shortlist has a slightly higher pre-refit winner count
  (1,861 vs 1,855) and an essentially tied post-refit count (1,956 vs 1,957).
- The timed split shortlist reaches 51.54% on-time success vs 40.78% for
  mutual RANSAC under the same matches, pools, seeds and 2.9 ms verification
  deadline. This is a whole-pipeline comparison, not an isolated component
  effect.
- The Open3D external solver baseline and the unseen-scene FPFH check are
  recorded separately below. They test transfer of the protocol, not a new
  claim of general registration accuracy.
- The controlled Blender room (section 10) gives a readable two-view sanity
  check with an exact camera reference; native split shortlist reaches
  0.32° / 0.0174 m vs 0.95° / 0.0533 m for mutual RANSAC on the same 768 FPFH
  queries.

### 0.2 Corrections and superseded records

- An earlier shared-input comparison ([first pass](../results/paired_768/report.json),
  [replay](../results/paired_768_replay/report.json)) gave 51.94% for the split shortlist with two
  deadline misses vs 40.98% for mutual RANSAC. The input-validation pass
  produced the 51.54% result in [PAIRED_RESULTS.md](PAIRED_RESULTS.md); the
  earlier record is retained but is not the current headline.
- The earlier shortlist study observed 52.04% with zero misses
  ([SHORTLIST_EXPANSION.md](SHORTLIST_EXPANSION.md),
  [first pass](../results/shortlist_refit_followup_heldout/report.json) and
  [replay](../results/shortlist_refit_followup_heldout_replay/report.json)).
  Repeated timing changes individual outcomes. The current record reports
  one missed deadline in 7,536
  calls and makes no zero-miss guarantee.
- The two Open3D development-calibration passes alone recommend different
  edge-length caps (4096 vs 3584). The frozen held-out caps are the pooled
  choice 20 / 4096 / 5120; see section 7.1.
- The total-system Python comparison and the matched native comparison are
  different experiments: the discussion reports 51.59%/51.49% for the initial
  split system passes and 50.88%/49.89% for the matched native split passes.
  Only the matched native controls isolate screening.
- No paper claim has been formally withdrawn. Superseded runs remain in
  `results/` so the history is visible rather than silently overwritten.

### 0.3 Limits

These limits apply unless a later check explicitly removes them:

- The seven held-out scenes were inspected repeatedly during development; the
  evaluation is not blind generalization. Pairs share fragments and scenes
  contribute unequal counts.
- The pose criterion (15 degrees, 0.30 m) and 2.9 ms CPU verification timer
  differ from the official 3DMatch registration-recall protocol. The timer is a
  soft target on a general-purpose OS, not a hard real-time guarantee.
- The separate matching timer starts with cached descriptors. Both matching
  and feature loading are outside the 2.9 ms verification timer.
- The certificate counts outliers of the supplied tentative correspondences
  under a single rigid motion and a residual bound. It does not establish that
  the returned pose is the true physical transform; symmetry counterexamples
  remain.
- The Lean formalization covers exact real arithmetic and the stated idealised
  model. The floating-point guard `64u max(...)`, greedy tightness, the Python/C
  implementation and timing measurements are not machine-checked.
- The external solver comparison is specific to this host, thread settings,
  correspondence inputs and calibrated iteration caps. It is not a general
  ranking of registration libraries.
- The unseen-scene check uses Open3D FPFH descriptors on 3DMatch training-split
  scenes because the published FCGF archive covers only the test scenes. It is
  a scene-and-descriptor transfer check, not an FCGF replication.
- The indoor scan studies use a 0.10 m residual tolerance. The controlled
  room uses synthetic geometry, FPFH and a 0.08 m tolerance (section 10).

## 1. Protocol and scope

The system and matched native timing experiments use the same 3DLoMatch inputs (10–30% overlap).

- 1,256 held-out 3DLoMatch pairs from seven scenes, plus RedKitchen (525 pairs)
  as the development scene. PREDATOR supplies the pair lists, and the
  SC2-PCR++ archive supplies the frozen FCGF descriptors.
- Three seeds (42, 43, 44), two timing passes, up to 768 source queries, up to
  5,000 target points, epsilon = 0.10 m, deadline = 2.9 ms. Four pairs have fewer
  than 768 queries.
- In the system and native timing comparisons, all methods share forward
  matches and mutual seed pools. The external solvers use the subsets in section 7. Shortlist
  methods also see the next three descriptor choices. Reference transforms are
  used only for evaluation.
- Success requires rotation error <= 15 degrees, translation error <= 0.30 m and
  verification time <= 2.9 ms. Missing or late poses remain in the denominator.

The [timing harness](../shomei/timed_benchmark.py) rotates method order after
warming each method on the first pair. The sampler uses 32,768 precomputed
triples per seed. The Python mutual control uses the first 2,048 raw draws
and finishes with a consensus fit when supported. Python reserves 0.65 ms.
The [native schedule](../shomei/deadline_refit.py) leaves a 1.75 ms margin,
so the four matched policies allocate 0.36 ms of their 1.15 ms window to
final selection and refinement. Streamed batches use up to 2,048 draws and
at most 16 fits initially, then 32. The scoring weights, admission gate and
pose separation thresholds are defined by the native schedule and the
[kernel](../shomei/native/rigid_batch.c).
The [fixed-cap driver](paper/tools/fixed_work.py) uses the same stream size
with a cap of 256 attempts and no timer.

Protocol details and reproduction commands are in
[PAIRED_RESULTS.md](PAIRED_RESULTS.md) and
[FRAGMENT_BENCHMARK.md](FRAGMENT_BENCHMARK.md).

## 2. Mathematical certificate and Lean formalization

The conflict test and clique-packing bound are in
[MATH.md](MATH.md) and Section 3 of the paper. The specified real-arithmetic
bounds and sampling identities are formalized in Lean 4 under `lean/`; the source is
[lean/README.md](../lean/README.md). The Lean source does not use `sorry`,
`admit` or user-defined axioms, and every theorem depends only on Lean's
standard axioms (`propext`, `Classical.choice`, `Quot.sound`). The development
has 25 theorems, including the distance-conflict implication, rigid inlier
upper bound, residual certificate bound, collision floor, combined witness,
incumbent skip rule, ordered-triple counts and conditional sampling fraction.

Verification:

```sh
python scripts/check_lean.py
```

The script runs `lake build` in `lean/` and prints `LEAN OK`. The Lean
formalization proves statements in real arithmetic; it does not prove the
floating-point implementation or empirical results. The empirical bound audit
is in section 6.

## 3. Fixed-fit-cap experiment

Record: [paper/fixed_work.csv](paper/fixed_work.csv) (3,768 rows: 1,256 pairs x
3 seeds). Protocol: [paper/README.md](paper/README.md#check-the-measurements).
Verification: `python -m docs.paper.tools.check`.

### 3.1 Generation

With the same native solver and forward score, screening at a 256-fit cap
increases the number of trials generating at least one correct pose from
1,996/3,768 = 52.97% to 2,645/3,768 = 70.20%. The screened search reached the
fit cap in 3,762 of 3,768 trials and attempted 964,074 fits (964,035 valid
poses), with a median of 3,292.5 raw draws per trial.

The forward winner's success count rises from 1,409 to 1,791: 497 trials
recovered, 115 lost, +10.14 percentage points (382 net trials).

### 3.2 Retention and selection

| Policy | Any correct | S winner | After refit |
|---|---:|---:|---:|
| 3 forward slots | 2,115 (56.13%) | 1,845 | 1,945 |
| 12 forward slots | 2,350 (62.37%) | 1,855 | 1,957 |
| 6 forward + 6 alternate (split) | 2,312 | 1,861 | 1,956 |

Moving from three to twelve slots gains 235 trials with a correct finalist
and loses none. The S winner gains 23 and loses 13 (net +10). After refitting,
the corresponding counts are +23 and −11 (net +12). Among the 235 trials
that first retain a correct pose with twelve slots, 19 have a correct S
winner. This subset accounts for 16 of the 23 post-refit gains. Of the
2,645 screened trials generating a correct pose, 530 lose every correct pose
before the three-slot list. Twelve slots reduce that to 295. The split policy's reassignment step
converts 113 failures into successes and loses 18 (+2.52 percentage points).
It recovers 93 of the 451 trials with a correct finalist but a failed S winner,
plus 20 trials with no correct finalist. After refit, split gains 10 and
loses 11 against twelve forward slots. All three screened forward winners
succeed on 1,791 trials.

## 4. Timed 768-query experiment

Records: [review_768 report](../results/review_768/report.json),
[review_768_replay report](../results/review_768_replay/report.json), and their
per-trial compressed CSVs. Verification:
`python -m scripts.verify_paired_results`.

### 4.1 Pooled result

Each method has 7,536 calls (1,256 pairs x 3 seeds x 2 passes). Times in
milliseconds. Medians and linearly interpolated 99th percentiles pool
individual calls. Scored is the median number of completed valid hypotheses.

| Method | On time | Rate | Scored | Late | Median | P99 | Max | Match + verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mutual RANSAC | 3,073 | 40.78% | 201 | 19 | 2.363 | 2.667 | 4.893 | 6.856 |
| Fast geometric filter | 3,697 | 49.06% | 145 | 19 | 2.360 | 2.620 | 5.630 | 6.830 |
| Certificate refit | 3,659 | 48.55% | 162 | 115 | 2.515 | 2.954 | 4.514 | 7.003 |
| Native filter | 3,669 | 48.69% | 188 | 0 | 1.115 | 1.294 | 2.565 | 5.601 |
| Native single winner | 3,719 | 49.35% | 350 | 0 | 1.163 | 1.355 | 2.080 | 5.652 |
| Native three finalists | 3,731 | 49.51% | 335 | 0 | 1.193 | 1.408 | 2.480 | 5.695 |
| Native split shortlist + refit | 3,884 | 51.54% | 276 | 1 | 1.088 | 1.349 | 4.745 | 5.606 |

The fast filter gains 624 net on-time successes over mutual. Of 3,750
correct Python refit estimates, 91 arrive late. Split gains 153 net over
three finalists and reduces median verification time by 54.0% against mutual.

The split shortlist gains 1,022 trials and loses 211 against mutual (811 net,
+10.76 percentage points). The lone overrun is Hotel UC pair 16 -> 50, seed 42,
pass 1: search 0.723 ms, refit 3.973 ms, total 4.745 ms, and the estimate also
failed the pose criterion. Pass rates differ slightly (51.59% and 51.49%);
aggregate rates and medians are the meaningful comparison.

### 4.2 Pair and scene breakdown

Scene gains range from 4.40 to 14.88 percentage points (equal-scene weighting
10.09; trial-weighted 10.76; leave-one-scene-out 9.53-11.81). Across six calls
per pair, the split method wins on 323 pairs, ties on 869 and loses on 64; it
succeeds six times on 537 pairs vs 365 for mutual, and both fail all six calls
on 491 pairs. The [paired results](PAIRED_RESULTS.md) and the reports'
`by_scene` fields give the scene breakdown.

The paper illustrates two first-pass outcomes at seed 42. On Hotel UMD 1
(42→55), mutual and split give 179.77° / 2.220 m (53 forward inliers) and
1.89° / 0.045 m (63). On MIT study (8→34), the same methods give 9.93° /
0.146 m (30) and 91.61° / 2.506 m (40). The
[replay](paper/tools/replay.py) checks reconstructed pose errors against
the [first-pass log](../results/review_768/pairs.csv.gz) to absolute
tolerance 0.000001 in degrees and metres. The log stores scalar errors,
not full poses.

### 4.3 Pose thresholds

Rescoring the saved pose errors gives the following on-time success rates,
with all 7,536 calls per method in each denominator. The
[paper checker](paper/tools/check.py) recomputes the counts and checks each
printed value against the two archived passes.

| Method | 5 deg / 0.10 m | 10 deg / 0.20 m | 15 deg / 0.30 m |
|---|---:|---:|---:|
| Mutual RANSAC | 14.56% | 31.44% | 40.78% |
| Python filter | 18.70% | 38.73% | 49.06% |
| Native single winner | 16.10% | 38.08% | 49.35% |
| Native three finalists | 15.07% | 37.38% | 49.51% |
| Native split + refit | 19.57% | 40.96% | 51.54% |

For the split shortlist, tightening only translation to 0.10 m at 15 deg
leaves 1,566 calls (20.78%). Tightening only rotation to 5 deg at 0.30 m
leaves 2,764 (36.68%). The primary criterion remains 15 deg / 0.30 m.

## 5. Matched native timing

Records: [native_review report](../results/native_review/report.json),
[native_review_replay report](../results/native_review_replay/report.json),
and compressed per-trial CSVs. Verification:
`python -m docs.paper.tools.check`.

Each report contains eight methods. Four are additional controls. The four
matched native policies below share the native kernel, schedule, margins and
alternate reassignment.

| Screen | Retention | On time | Rate | Scored | Median (ms) | Max (ms) | Late |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | 12 forward | 3,170 | 42.06% | 358 | 1.125 | 3.238 | 1 |
| On | 3 forward | 3,834 | 50.88% | 276 | 1.045 | 3.239 | 1 |
| On | 12 forward | 3,832 | 50.85% | 275 | 1.112 | 3.201 | 1 |
| On | 6 forward + 6 alternate | 3,797 | 50.38% | 251 | 1.126 | 2.940 | 1 |

Screening with twelve-slot retention gains 872 calls and loses 210, moving
the pooled on-time count from 3,170 to 3,832 (+662 net, +8.78 percentage
points). The seven scene gains range from 2.08 to 11.39 percentage points.
Excluding each scene in turn and pooling calls in the six remaining scenes
gives 8.24 to 9.19 points. This descriptive sensitivity check uses both
native passes and keeps all repeats of a pair together. The split list gains 97
calls and loses 132 against twelve forward slots. Its rate is lower in both
passes (50.88% and 49.89%). The fixed-cap near-tie likewise gives little
reason to split the list when the refit policy is held fixed.

## 6. Fragment bound audit and failure audit

Records: [fragment held-out candidates](../results/fragment_heldout_full/candidates.csv),
[fragment report](../results/fragment_heldout_full/report.json),
[failure audit report](../results/failure_audit_heldout/report.json) and
[replayed prefixes](../results/failure_audit_heldout/trials.csv).
Detailed interpretation: [FRAGMENT_RESULTS.md](FRAGMENT_RESULTS.md),
[FAILURE_AUDIT.md](FAILURE_AUDIT.md).

The fragment study uses up to 256 queries per pair and covers 1,117 3DMatch pairs and 1,256 3DLoMatch
pairs (2,292 distinct pairs; the two lists share 81 pairs; 2,373 entries) with
three candidate maps per pair (7,119 maps total). Bound audit:

- Every one of the 7,119 maps had a strictly tighter clique bound than pair
  bound; 0 reference or fitted inlier counts exceeded the bound.
- Mean certified outlier fraction: pairs 36.09% -> cliques 63.63% on 3DMatch;
  pairs 47.07% -> cliques 84.69% on 3DLoMatch.
- Cliques excluded 25% inlier support on 4,542 maps; pair witnesses excluded
  none (0). The 25% test is a geometry-only consequence of the conflict graph.
- Selecting the smallest clique bound on 3DLoMatch gave 28.90% pose success
  with 512 uniform RANSAC draws vs 29.38% for raw FCGF. The certificate is for
  triage and upper limits, not an optimal map selector.

The earlier 256-query run ([pass 1](../results/hypothesis_ranking_heldout/pairs.csv)
and [pass 2](../results/hypothesis_ranking_heldout_replay/pairs.csv),
`native_soft_rank`) had 3,425 successes in 7,536 trials. Among the
4,111 failures, 1,995 had a correct candidate in the scored prefix and 296
more had one later in the same 32,768-draw stream. Fitting reference inliers
from top-choice matches succeeded in 355 of the remaining trials and failed
in 1,465. Across all failures, 2,257 had fewer than three mutual matches
within 0.10 m at the reference pose. In 1,080 cases the top-choice reference
fit failed but selecting among eight descriptor candidates with the reference
pose gave a successful fit. These diagnostics require the reference pose.

## 7. External solver baseline (Open3D)

Detailed protocol and caveats: [EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md).
Records: `results/open3d_baseline*`, `results/open3d_dev_calibration*`.
Verification:

```sh
python -m scripts.verify_open3d_calibration
python -m scripts.verify_external_baseline
```

### 7.1 Development calibration

The 525 RedKitchen development pairs were run in two calibration
passes (1,050 runs per configuration). Open3D RANSAC has no wall-clock cap.
The frozen caps are the pooled selection that maximizes dev on-time success
among configurations with pooled median <= 2.9 ms. The single passes alone
recommend edge caps 4096 vs 3584, so the two-pass pooling matters:

- single pass 1: 20 / 4096 / 5120
- single pass 2: 20 / 3584 / 5120
- pooled frozen caps: 20 / 4096 / 5120

### 7.2 Held-out result

Same 1,256 pairs, up to 768 queries and 5,000 targets, seeds 42/43/44,
epsilon 0.10 m and a 2.9 ms budget. Open3D reported a maximum of 24 threads.
The SHOMEI C kernel is serial. Per-call thread usage was not measured. Both passes contain 3,768 calls per method (7,536 pooled):

| Method | On time | Rate | Late | Median | Max | Match + verify |
|---|---:|---:|---:|---:|---:|---:|
| native_shortlist_refit_large | 3,924 | 52.07% | 0 | 1.096 | 2.142 | 5.589 |
| mutual | 3,074 | 40.79% | 20 | 2.364 | 3.973 | 6.844 |
| open3d_ransac_pool_edge | 2,928 | 38.85% | 11 | 1.440 | 3.589 | 5.894 |
| open3d_ransac_edge | 1,735 | 23.02% | 955 | 2.188 | 10.868 | 6.708 |
| open3d_ransac | 295 | 3.91% | 757 | 2.428 | 5.555 | 6.921 |
| open3d_fgr | 158 | 2.10% | 2,634 | 1.952 | 122.494 | 6.735 |

Open3D's per-hypothesis scoring (KD-tree fitness), 0.9 edge checker and threading
differ from SHOMEI's indexed residual masks and serial kernel. The
comparison is evidence about this host/protocol, not a library ranking.

## 8. Unseen-scene transfer check (FPFH)

Detailed protocol and caveats: [UNSEEN_SCENES.md](UNSEEN_SCENES.md). Records:
`results/unseen_scenes*`. Verification:

```sh
python -m scripts.verify_unseen_scenes
python -m scripts.verify_blind_archive
```

Five training-split scenes (one per source family: `7-scenes-chess`,
`analysis-by-synthesis-apt2-luke`, `bundlefusion-office3`,
`rgbd-scenes-v2-scene_05`, `sun3d-brown_cs_3-brown_cs3`), up to 32 fragments per scene.
The 325 pairs have 10–30% directed overlap within 3 cm. Each pass contains
2,925 rows across three methods (975 calls apiece). Three seeds and two
passes give 1,950 calls per method. FPFH uses the SC2-PCR recipe (5 cm voxel, normals
0.10 m/30 nn, FPFH 0.25 m/100 nn), validated against their RedKitchen NPZ at
median cosine similarity 0.999999. Pooled two-pass result (1,950 calls/method):

| Method | On time | Rate | Late | Median | Max | Match + verify |
|---|---:|---:|---:|---:|---:|---:|
| native_shortlist_refit_large | 624 | 32.00% | 2 | 1.086 | 3.086 | 1.977 |
| fast_filter | 197 | 10.10% | 415 | 2.367 | 12.175 | 3.385 |
| mutual | 116 | 5.95% | 8 | 2.355 | 3.981 | 3.242 |

Per-scene native rates are 23.4%, 50.6%, 23.1%, 45.0% and 10.9% (the five
scenes above); fast filter and mutual are lower in every scene. The descriptor
family and scene set differ from the FCGF test-scene table, so the numbers are
not directly comparable to section 4.

## 9. Lean 4 formalization

Records: `lean/`, [lean/README.md](../lean/README.md),
`scripts/check_lean.py`, `tests/test_lean_proofs.py`. Verification:

```sh
python scripts/check_lean.py
```

The project pins Lean `v4.37.0-rc2` and Mathlib `v4.37.0-rc2`, builds 25
theorems with no `sorry`/`admit`/user `axiom`, and prints `LEAN OK`. See
section 2 for scope. The check requires a Lean toolchain and Mathlib cache;
the standard-library verifiers above do not.

## 10. Controlled Blender room demonstration

A simple textured room was built in Blender and photographed by two cameras at
different angles: `2400 x 1800` Cycles renders at 256 samples (`view_a.png`,
`view_b.png`), with the exact camera relative pose as reference. Each cloud
uses a visibility-filtered subset of a single mesh sample, with independent
2.5 mm Gaussian noise per coordinate (13,026 and 13,098 points). Sampling
uses the same angular window for both views. Reprojection uses each camera's
own lens (29.5 mm and 31 mm) from the
[scene metadata](../results/blender_room/scene_meta.json). FPFH uses a 4 cm voxel, 0.10 m normals
radius and 0.20 m feature radius. With 768 source queries, epsilon = 0.08 m,
seed 42 and a 1 s demo budget:

| Method | Rotation error | Translation error | Inliers | Pose |
|---|---:|---:|---:|---|
| Mutual RANSAC | 0.95° | 0.0533 m | 47 | passes |
| SHOMEI native split shortlist | **0.32°** | **0.0174 m** | **48** | passes |

The mutual pool contains 406 matches; 37 mutual matches, 45 top-1 matches and
96 top-4 shortlists are within 0.08 m of the reference match. The overlay board
shows the exact reference pose and the SHOMEI estimate side by side on View B.
The [display record](../results/blender_room/projection.json) lists
4,846 and 4,848 source points, respectively, whose squared distance to
the nearest target is at most 0.075 m². This display cutoff is independent of the 0.08 m
inlier tolerance. Of 48 forward inliers under the split estimate, 45 also
satisfy the reference tolerance. The match board favours same-object pairs.
All 20 displayed matches are reference-consistent (0 amber). The full
protocol, scene description and limits are in
[BLENDER_ROOM.md](BLENDER_ROOM.md); the recorded report is
[registration_report.json](../results/blender_room/registration_report.json).
This is a controlled synthetic sanity check, not a deadline or real-scan
generalization result.

## 11. Reproduction commands

From the repository root, with `.venv` active where needed:

```sh
python -m scripts.verify_paired_results
python -m scripts.verify_open3d_calibration
python -m scripts.verify_external_baseline
python -m scripts.verify_unseen_scenes
python -m scripts.verify_claims
python -m docs.paper.tools.check
python -W error::RuntimeWarning -m unittest discover -s tests
python scripts/check_lean.py
```

`scripts/verify_claims.py` checks that every row in [CLAIMS.md](CLAIMS.md) has
an existing evidence section and matches the recorded result files.
`scripts/verify_paired_results`, the Open3D/unseen verifiers and
`docs.paper.tools.check` use only the Python standard library. The full rerun
commands (GPU matching, native build and archive downloads) are in
[PAIRED_RESULTS.md](PAIRED_RESULTS.md), [EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md)
and [UNSEEN_SCENES.md](UNSEEN_SCENES.md).

## 12. Detailed experiment documents

- [PAIRED_RESULTS.md](PAIRED_RESULTS.md) - timed 768-query comparison and protocol.
- [FRAGMENT_BENCHMARK.md](FRAGMENT_BENCHMARK.md) /
  [FRAGMENT_RESULTS.md](FRAGMENT_RESULTS.md) - fragment candidate study.
- [FAILURE_AUDIT.md](FAILURE_AUDIT.md) - failure-category replay.
- [EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md) - Open3D solvers.
- [UNSEEN_SCENES.md](UNSEEN_SCENES.md) - training-split FPFH check.
- [BLIND_ETH.md](BLIND_ETH.md) - label-blind ETH test and single-CPU comparison.
- [BLENDER_ROOM.md](BLENDER_ROOM.md) - controlled two-view rendered-room demo.
- [MATH.md](MATH.md) - certificate assumptions and witness proof.
- Earlier design and experiment records: [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md),
  [MUTUAL_RANSAC.md](MUTUAL_RANSAC.md), [TIMED_RANSAC.md](TIMED_RANSAC.md),
  [ADAPTIVE_RANSAC.md](ADAPTIVE_RANSAC.md), [DEADLINE_REFIT.md](DEADLINE_REFIT.md),
  [EXTENDED_SEARCH.md](EXTENDED_SEARCH.md), [DENSE_STREAM_SEARCH.md](DENSE_STREAM_SEARCH.md),
  [HYPOTHESIS_RANKING.md](HYPOTHESIS_RANKING.md), [REVERSE_FINALIST_RANK.md](REVERSE_FINALIST_RANK.md),
  [SHORTLIST_EXPANSION.md](SHORTLIST_EXPANSION.md), [RGBD_PILOT.md](RGBD_PILOT.md),
  [PILOT_RESULTS.md](PILOT_RESULTS.md).

## 13. Independent ETH evaluation

All 713 pairs in the 3DSmoothNet ETH subset enter the roster, with 184
Gazebo summer, 289 Gazebo winter, 115 Wood autumn and 125 Wood summer
pairs. These are four sequences at two sites. The feature and reference
conventions, calibration procedure and reproduction commands are in
[BLIND_ETH.md](BLIND_ETH.md). A protocol file records the calibration on 80
indoor FPFH pairs and fixes the test settings before the solver runs.

The experiment uses one logical CPU, the same cached FPFH front end across
methods, and common 2.9, 10 and 30 ms targets. Shared matching is recorded
separately. A correct pose must be within 15 degrees and 0.30 m. The
on-time outcome additionally requires the verification call to finish
within budget. Three test calls per pair yield 2,139 calls for each
method and budget. The archive includes eventual pose accuracy, deadline
misses, p95 and p99 latency, per-sequence summaries and paired counts.
[Recorded report](../results/blind_eth/report.json)

| Method | On time at 2.9 ms | On time at 10 ms | On time at 30 ms |
|---|---:|---:|---:|
| SHOMEI split shortlist | 239 | 238 | 238 |
| SHOMEI forward stream | 205 | 205 | 205 |
| Open3D reciprocal RANSAC | 11 | 5 | 208 |
| Open3D all-forward RANSAC | 17 | 60 | 162 |
| Open3D reciprocal FGR | 5 | 107 | 107 |
| SC2-PCR | 0 | 0 | 335 |

SC2-PCR returned 366 correct poses at each budget. Its median call
took about 28 ms. At 30 ms, 120 of its calls were late, including 31
with correct poses. The split shortlist had zero late calls at all three
targets. The median shared CPU matching time was 46.756 ms per pair.

## 14. Low-overlap FCGF replication

The [ETH3D protocol](BLIND_FCGF.md) uses 299 held-out pairs from 113
fragments. The pair counts for cable clutter, mannequin, bench and lab
are 42, 88, 120 and 49. All pairs have 10–30% directed overlap at 3 cm
and use disjoint depth frames. Two sequences use Vicon trajectories and
two use structure-from-motion references. The offline descriptor audit
checked 22,498 RedKitchen rows against the pinned 5 cm FCGF checkpoint.

| Native control | On time at 2.9 ms | On time at 10 ms | On time at 30 ms |
|---|---:|---:|---:|
| Twelve forward slots, no screening | 98 | 101 | 95 |
| Twelve forward slots, screening | 110 | 109 | 111 |
| Three forward slots, screening | 115 | 112 | 115 |

All entries use the same 897 pair–seed cases and a 1.75 ms reserve.
Screening gains 40 and loses 28 at 2.9 ms, gains 27 and loses 19 at
10 ms, and gains 24 and loses 8 at 30 ms. At 2.9 ms, the bench sequence
loses six net successes and no solver succeeds on cable clutter. The
shared matching median is 18.627 ms. The nine configurations produce
24,219 verification trials in total. The
[archived report](../results/blind_fcgf/report.json) includes all
comparators, per-sequence results and latency tails.

## 15. Fixed-cap FCGF replay and failure audit

Protocol and interpretation: [FCGF_FIXED_CAP.md](FCGF_FIXED_CAP.md). The
label-blind prediction run uses the same 299-pair roster, frozen FCGF features,
CPU and seeds as section 14. Each of four policies has 897 pair--seed trials.
The primary comparison gives each arm up to 256 fit opportunities. The
screened arm consumes more random draws until it reaches the cap; the
unscreened arm uses the first 256 distinct-index triples. A separate diagnostic
fixes the first 256 raw triples, so the number of accepted fits can differ.

| Policy | Correct generated | Correct retained | Forward winner | Combined-score winner | After refit |
|---|---:|---:|---:|---:|---:|
| 12 forward, screened | 353 | 231 | 101 | 99 | 115 |
| 12 forward, unscreened | 265 | 175 | 75 | 75 | 90 |
| 3 forward, screened | 353 | 150 | 101 | 100 | 116 |
| 6 forward + 6 alternate, screened | 353 | 209 | 101 | 106 | 120 |

The 12-slot screened arm gains 119 and loses 31 trials with a correct fit,
gains 80 and loses 24 with a correct retained pose, and gains 46 and loses 21
after refitting. It consumes a median 2,986 raw draws per pair--seed; the
unscreened arm consumes 273. Over the shared 256-draw prefix, the screened arm
accepts 31,808 fit opportunities and generates a correct pose in 176 trials;
the unscreened arm accepts 210,977 and generates one in 255.

On `cables_3`, the reference-aligned top-1 match is within 10 cm for 378 of
29,841 queries; only 20 of 1,320 mutual matches pass, and 33 of 42 pairs have
no such mutual match. The first four choices support 892 queries. At the
fixed-fit cap, screened and unscreened generation succeeds in 1 and 5 of 126
pair--seed trials; neither final estimate succeeds. The selected overlap
median is 18.53% (range 10.09--29.95%).

On `sfm_bench`, screening changes candidate generation from 113 to 139 and
retention from 74 to 93, but the after-refit counts are 39 unscreened and 38
screened. In the timed archive, screened-only versus unscreened-only successes
are 12/18 at 2.9 ms, 6/13 at 10 ms and 8/6 at 30 ms. The differing 2.9 ms
trials have mean top-1 support 35.9 for screened-only and 33.3 for
unscreened-only wins; mean mutual inlier rates are 13.31% and 12.41%. The
timed archive contains final poses and latencies but not candidate-level
traces, so it does not identify a single mechanism for the short-budget loss.

Records: [`results/blind_fcgf_fixedcap`](../results/blind_fcgf_fixedcap),
including the frozen protocol, label-blind candidate poses, per-trial scored
outcomes and report. Verification and reproduction commands are in
[FCGF_FIXED_CAP.md](FCGF_FIXED_CAP.md).
