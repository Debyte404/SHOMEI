# SHOMEI · 証明

**Finding a rigid alignment between two 3D scans when most point matches are wrong.**

[Read the preprint](docs/paper/SHOMEI.pdf) · [Figures, source and replication](docs/paper/README.md)

SHOMEI uses a simple geometric test to reject inconsistent triples of matches before spending
time fitting a pose. A Python experiment harness pairs a C11 solver with frozen
FCGF point descriptors. The project also includes a [proof](docs/MATH.md) of
a lower bound on the number of inconsistent matches and a [Lean 4 formalization](lean/README.md)
of the exact-arithmetic statements. Current claims are indexed in
[CLAIMS.md](docs/CLAIMS.md), measured in [EVIDENCE.md](docs/EVIDENCE.md), and
audited in [CRITIQUE.md](docs/CRITIQUE.md); [docs/README.md](docs/README.md)
maps the record.

## Low-overlap registration

On **1,256 3DLoMatch scan pairs**, the split shortlist raised on-time pose success
by **10.76 percentage points** over this project's mutual-neighbor RANSAC baseline.
Median CPU verification time fell by **54%**. Both methods received the same
forward matches and mutual seed pool.

![On-time success improved in all seven scenes, by 4.4 to 14.9 percentage points](docs/paired_success.png)

| Method | On-time successes | Rate | Median verification | Over 2.9 ms |
|---|---:|---:|---:|---:|
| Mutual-neighbor RANSAC | 3,073 / 7,536 | 40.78% | 2.363 ms | 19 |
| Geometric filter, Python | 3,697 / 7,536 | 49.06% | 2.360 ms | 19 |
| Three finalists, native | 3,731 / 7,536 | 49.51% | 1.193 ms | 0 |
| **Split shortlist + refit, native** | **3,884 / 7,536** | **51.54%** | **1.088 ms** | **1** |

A success requires rotation error ≤ 15°, translation error ≤ 0.30 m, and
verification within 2.9 ms. Each pair ran with three seeds in two timing passes.
The deadline applies to verification only. Median GPU matching plus CPU
verification took **5.606 ms** for the split shortlist, starting from cached
features. The slowest verification took 4.745 ms.

The seven scenes were reused during development. These measurements describe
this protocol and machine. They use a different metric from official 3DMatch
registration recall. [All seven methods, timings, limitations and reproduction](docs/PAIRED_RESULTS.md)

Follow-up checks compare the native verifier with [Open3D correspondence RANSAC and FGR](docs/EXTERNAL_BASELINE.md)
on the same matches and deadline, and test [unseen training-split scenes](docs/UNSEEN_SCENES.md)
with FPFH descriptors. The [label-blind ETH study](docs/BLIND_ETH.md) uses
the same FPFH front end for all solvers and tests three CPU time budgets
with process affinity to one logical CPU.
The [low-overlap FCGF replication](docs/BLIND_FCGF.md) uses those budgets
on distinct RGB-D sequences and repeats the matched screening comparison.

With at most 256 fits, twelve forward slots retained a correct pose in 235
trials where three slots retained none. The reranker picked a correct pose
in only 19 of those trials. Across all 3,768 trials the wider list gained 23
successes after refitting and lost 11. [Fixed-cap evidence](docs/EVIDENCE.md#32-retention-and-selection)

In the preprint's matched native ablation, screening improved on-time success
from 42.06% to 50.85% with the same twelve-slot shortlist and refit. Three
forward slots reached 50.88%. The split shortlist reached 50.38% in these
passes. [Matched timing protocol and records](docs/paper/README.md#repeat-the-matched-native-timing-comparison)

## Try it without scan data

From the checkout, run the following with Python 3.10 or newer. The first
command checks the archived results using only the Python standard library.

```sh
python -m scripts.verify_paired_results
python -m venv .venv
```

On Windows PowerShell, run the following commands. On Linux or macOS, use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m shomei.benchmark --output .cache/synthetic
```

The synthetic benchmark runs 240 checks with NumPy. Native tests skip until
you [build the Windows x64 scorer](docs/PAIRED_RESULTS.md#run-the-timed-benchmark).
The CPU examples need neither a GPU nor model weights.

## How the geometry helps

A rigid motion preserves distances. If two proposed matches each land within
ε of their targets, the distance between their source points and the distance
between their target points can differ by at most 2ε. A larger discrepancy
proves at least one match must fail.

```python
import numpy as np
from shomei import certify_residuals

source = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [0, 0, 1.]])
matched = source + [0.4, -0.2, 0.1]
matched[-1, 2] += 3  # corrupt one match

result = certify_residuals(source, matched, epsilon=0.10)
print(result.bound, result.inlier_upper)  # 1 3
```

The [certificate](shomei/certificate.py) finds disjoint groups of mutually
incompatible matches. At most one match in each group can be correct.
The example proves at least one outlier and at most three inliers under
any single rigid pose. Symmetry can still make a wrong alignment look consistent.

The [timed solver](shomei/deadline_refit.py) checks this same distance rule on
sampled triples as needed. The [C kernel](shomei/native/rigid_batch.c) fits and
scores surviving poses. Six shortlist slots favor the forward score and six
consider alternate descriptor matches. The solver reranks finalists using the
top four target choices and tries one refit when time permits. The distance
rule and certificate bounds are machine-checked in [Lean 4](lean/README.md) in
exact real arithmetic. The sampling, ranking and refit policies are empirical.

## Explore the experiments

- [Synthetic trials](results/synthetic_summary.json) test exact target identities.
  With 32 swapped identities out of 128, duplicate counting detected zero errors.
  The combined bound detected all 32 on average across 20 seeds.
- [RGB-D pilot](docs/RGBD_PILOT.md) and [results](docs/PILOT_RESULTS.md) use
  reference-filtered correspondences. The [fragment study](docs/FRAGMENT_RESULTS.md)
  evaluates partial overlap on 7,119 candidate maps.
- [Experiment plan](docs/EXPERIMENT_PLAN.md), [mutual sampling](docs/MUTUAL_RANSAC.md),
  [time budgets](docs/TIMED_RANSAC.md), [adaptive sampling](docs/ADAPTIVE_RANSAC.md),
  [native refitting](docs/DEADLINE_REFIT.md) and [extended search](docs/EXTENDED_SEARCH.md)
  document the early design decisions.
- [Ranking](docs/HYPOTHESIS_RANKING.md), [failure replay](docs/FAILURE_AUDIT.md),
  [denser matching](docs/DENSE_STREAM_SEARCH.md), [finalist evidence](docs/REVERSE_FINALIST_RANK.md)
  and [shortlist expansion](docs/SHORTLIST_EXPANSION.md) explain why the solver
  keeps multiple plausible poses.
- [External solvers](docs/EXTERNAL_BASELINE.md) compare the native verifier with
  Open3D 0.20 correspondence RANSAC variants and FGR on the same matches and deadline.
  [Unseen scenes](docs/UNSEEN_SCENES.md) evaluate the pipeline on five 3DMatch
  training-split scenes with FPFH descriptors.
- [Lean 4 formalization](lean/README.md) machine-checks 25 exact-arithmetic
  theorems: the distance-conflict Proposition, clique-packing and collision
  bounds, the combined witness, the skip rule and the sampling identities.
  `scripts/check_lean.py` builds the project and checks axioms.
- [Controlled Blender room demo](docs/BLENDER_ROOM.md) renders a simple textured
  room from two angles at 2400 x 1800 and overlays SHOMEI's registration on the
  Cycles renders (native split shortlist 0.32° / 0.0174 m on 768 FPFH queries).

## Attribution

Teerth Sharma's [*π₀ Does Not Lie*](https://arxiv.org/abs/2612.32432) and
[Caustic](https://github.com/teerthsharma/caustic) inspired the count-based
certificate. [TEASER](https://arxiv.org/abs/2001.07715) and
[MAC](https://arxiv.org/abs/2305.10854) are prior work on geometric
compatibility and clique-based registration. The [data protocol](docs/FRAGMENT_BENCHMARK.md)
credits 3DMatch, OverlapPredator, FCGF and the SC²-PCR++ feature archive.
