# SHOMEI · 証明

We study rigid alignment between 3D scans when they share little area and many proposed feature matches are wrong. SHOMEI combines a geometric consistency test with a time-bounded pose solver that keeps several plausible hypotheses in play.

[Read the preprint](docs/paper/SHOMEI.pdf) | [Figures, source and replication](docs/paper/README.md) | [Latest GitHub release](https://github.com/Debyte404/SHOMEI/releases/latest)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25778253.svg)](https://doi.org/10.5281/zenodo.25778253)

The public preprint is version 1.0.1 and has not been peer reviewed. The project also includes a [proof](docs/MATH.md) of a lower bound on inconsistent matches and a [Lean 4 formalization](lean/README.md) of the exact-arithmetic statements. The current claims and supporting records are indexed in [CLAIMS.md](docs/CLAIMS.md), [EVIDENCE.md](docs/EVIDENCE.md), [CRITIQUE.md](docs/CRITIQUE.md), and [docs/README.md](docs/README.md).

**Citation:** Chetri, A. (2026). *SHOMEI - Geometric Screening and Pose Retention for Low-Overlap 3D Registration* (Version v1.0.1). Zenodo. [https://doi.org/10.5281/zenodo.25778253](https://doi.org/10.5281/zenodo.25778253)

## Examples

![Rendered room pair with correspondences used for the illustrated registration](docs/paper/figures/readme_room_registration.png)

*An example registration between two views of the rendered room. Green lines show the illustrated correspondences.*

![Input fragments, Mutual RANSAC result, split shortlist result, and reference](docs/paper/figures/readme_fragment_comparison.png)

*On this fragment example, Mutual RANSAC has 179.77° rotation error and 2.220 m translation error. The split shortlist has 1.89° and 0.045 m error. The reference is used for evaluation.*

## Main measured result

On 1,256 3DLoMatch scan pairs, the split shortlist increased on-time pose success by 10.76 percentage points over this project's mutual-neighbor RANSAC baseline. Median CPU verification time was 1.088 ms, compared with 2.363 ms for the baseline. Both methods received the same forward matches and mutual seed pool.

| Method | On-time successes | Rate | Median verification | Runs over 2.9 ms |
|---|---:|---:|---:|---:|
| Mutual-neighbor RANSAC | 3,073 / 7,536 | 40.78% | 2.363 ms | 19 |
| Geometric filter, Python | 3,697 / 7,536 | 49.06% | 2.360 ms | 19 |
| Three finalists, native | 3,731 / 7,536 | 49.51% | 1.193 ms | 0 |
| **Split shortlist + refit, native** | **3,884 / 7,536** | **51.54%** | **1.088 ms** | **1** |

A success requires rotation error at most 15°, translation error at most 0.30 m, and CPU verification within 2.9 ms. Each pair was run with three seeds in two timing passes. The deadline applies to verification; with cached features, median GPU matching plus CPU verification for the split shortlist was 5.606 ms. Its slowest verification took 4.745 ms.

These seven scenes were reused during development, so this benchmark does not establish generalization to unseen scenes. The metric also differs from official 3DMatch registration recall. See [all methods, timing details, limitations, and reproduction steps](docs/PAIRED_RESULTS.md).

## Further evaluations

- [External baselines](docs/EXTERNAL_BASELINE.md) compare the native verifier with Open3D correspondence RANSAC and FGR using the same matches and deadline.
- [Unseen scenes](docs/UNSEEN_SCENES.md) evaluate the pipeline on five 3DMatch training-split scenes with FPFH descriptors.
- The [label-blind ETH study](docs/BLIND_ETH.md) uses a shared FPFH front end and three CPU budgets. Its pair roster was selected using reference information; predictions were frozen before labels were used to score results.
- The [low-overlap FCGF replication](docs/BLIND_FCGF.md) tests distinct RGB-D sequences and includes a fixed-cap comparison. It reports where screening helped and where it did not.
- [Fixed-cap shortlist evidence](docs/EVIDENCE.md#32-retention-and-selection) records both retained poses and downstream reranking outcomes.
- The [matched native ablation](docs/paper/README.md#repeat-the-matched-native-timing-comparison) compares screening and shortlist policies under a shared timing protocol.

## Run the lightweight checks

These commands check the archived results and run the synthetic CPU example without downloading scan data or model weights. Use Python 3.10 or newer.

```sh
python -m scripts.verify_paired_results
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m shomei.benchmark --output .cache/synthetic
```

On Linux or macOS, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Native tests skip until you [build the Windows x64 scorer](docs/PAIRED_RESULTS.md#run-the-timed-benchmark).

## The geometric test

A rigid motion preserves distances. If two proposed matches each land within ε of their targets, the distance between the source points and the distance between the target points can differ by at most 2ε. A larger discrepancy proves that at least one match must fail.

```python
import numpy as np
from shomei import certify_residuals

source = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [0, 0, 1.]])
matched = source + [0.4, -0.2, 0.1]
matched[-1, 2] += 3  # corrupt one match

result = certify_residuals(source, matched, epsilon=0.10)
print(result.bound, result.inlier_upper)  # 1 3
```

The [certificate](shomei/certificate.py) finds disjoint groups of mutually incompatible matches. At most one match in each group can be correct. This example proves at least one outlier and at most three inliers under any single rigid pose; symmetry can still make a wrong alignment look consistent.

The [timed solver](shomei/deadline_refit.py) checks the same distance rule on sampled triples. The [C kernel](shomei/native/rigid_batch.c) fits and scores surviving poses. Six shortlist slots favor the forward score and six consider alternate descriptor matches. The solver reranks finalists using the top four target choices and attempts one refit when time permits. The distance rule and certificate bounds are machine-checked in [Lean 4](lean/README.md) in exact real arithmetic. Sampling, ranking, and refit policies are empirical.

## Project records

- [Synthetic trials](results/synthetic_summary.json) test exact target identities. With 32 swapped identities out of 128, duplicate counting detected zero errors; the combined bound detected all 32 on average across 20 seeds.
- [RGB-D pilot](docs/RGBD_PILOT.md), [pilot results](docs/PILOT_RESULTS.md), and the [fragment study](docs/FRAGMENT_RESULTS.md) document reference-filtered correspondences and partial-overlap experiments.
- [Experiment plan](docs/EXPERIMENT_PLAN.md), [mutual sampling](docs/MUTUAL_RANSAC.md), [time budgets](docs/TIMED_RANSAC.md), [adaptive sampling](docs/ADAPTIVE_RANSAC.md), [native refitting](docs/DEADLINE_REFIT.md), and [extended search](docs/EXTENDED_SEARCH.md) record earlier design choices.
- [Ranking](docs/HYPOTHESIS_RANKING.md), [failure replay](docs/FAILURE_AUDIT.md), [denser matching](docs/DENSE_STREAM_SEARCH.md), [finalist evidence](docs/REVERSE_FINALIST_RANK.md), and [shortlist expansion](docs/SHORTLIST_EXPANSION.md) explain how the solver handles competing pose hypotheses.
- The [Lean 4 formalization](lean/README.md) machine-checks 25 exact-arithmetic theorems. `scripts/check_lean.py` builds the project and checks axioms.
- The [Blender room demo](docs/BLENDER_ROOM.md) renders two views at 2400 × 1800 and overlays registration on the Cycles renders. The native split shortlist measured 0.32° rotation error and 0.0174 m translation error on 768 FPFH queries.

## Attribution

Teerth Sharma's [*π₀ Does Not Lie*](https://arxiv.org/abs/2612.32432) and [Caustic](https://github.com/teerthsharma/caustic) informed the count-based certificate. [TEASER](https://arxiv.org/abs/2001.07715) and [MAC](https://arxiv.org/abs/2305.10854) are prior work on geometric compatibility and clique-based registration. The [data protocol](docs/FRAGMENT_BENCHMARK.md) credits 3DMatch, OverlapPredator, FCGF, and the SC²-PCR++ feature archive.

## License

Code, manuscript source, author-created figures and trial records are released under the [MIT License](LICENSE). The Eurographics style files in `docs/paper` retain their original notices.
