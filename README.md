# SHOMEI · 証明

**Geometry-aware certificates for unreliable 3D correspondences**

SHOMEI explores whether deterministic error-count lower bounds can identify and
help repair unreliable learned point-cloud matching using only the tentative
correspondences at inference time. The project includes a proof, controlled
synthetic tests, an RGB-D pilot, and a held-out benchmark with frozen pretrained
point-cloud descriptors.

## The observation

Suppose `n` reference points have distinct true target IDs under a common rigid
transformation. If `m` distinct target IDs are predicted, the Caustic orbit-count
certificate says at least `n-m` predictions must be wrong.

This does not detect a wrong permutation. Rigid geometry provides a further signal.
For two correct pairs `(p_i, q[a_i])` and `(p_j, q[a_j])` with residual at most
`epsilon` under the same rigid motion, the following must hold:

```
abs(||p_i - p_j|| - ||q[a_i] - q[a_j]||) <= 2 * epsilon
```

If this fails, at least one pair is wrong. Count disjoint contradictory pairs, then
count duplicate targets among the remaining inputs. These are disjoint witnesses,
so their lower bounds add. Take the largest valid bound across several deterministic
greedy witness packings and the original collision bound.

See [proof and limitations](docs/MATH.md) for the full argument.

## Quick start

From this directory (Python 3.10+; NumPy only is required):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[plot]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m shomei.benchmark
```

Or on Linux/macOS replace the Python command with `.venv/bin/python`. Install only
if a compatible environment is not already available. No CUDA, internet access or
trained model is needed for Phase 0. Optional plots require Matplotlib.

On Windows, `powershell -File scripts/check_env.ps1`
prints diagnostic information (no installation or configuration changes). Running the commands in that script manually is also sufficient.

## Initial observed results

The included results are from **synthetically injected errors**, not a model's
hallucinations. 20 seeds, 128 irregular points per scene, and bounded positional noise
(`epsilon = 0.01`), for 240 separate certificate comparisons.

| Error type | Actual wrong | Original count bound | Combined bound |
|---|---:|---:|---:|
| Collapsed to one ID, 25% | 32 | 32 | 32 |
| Wrong permutation, 25% | 32 | 0 | 32 |
| Random wrong IDs, 25% | 32 | 25.6 | 32 |

Values are means over 20 seeds. The test suite includes 256 exhaustive small maps,
bounded-noise cases and a symmetry counterexample. No bound was violated in this
run. These settings are unusually favorable (irregular, full-overlap point sets
with exactly known identities and small noise); tightness on real scans is unknown.

![Synthetic results](results/synthetic_summary.png)

Outputs: [trial CSV](results/synthetic_trials.csv), [summary JSON](results/synthetic_summary.json).

## Research protocol

The [research plan](docs/EXPERIMENT_PLAN.md) defines the matching, intervention,
and verification experiments. The [proof](docs/MATH.md) covers both exact target
IDs and tolerance-based inliers. Candidate selection is an empirical question
because two candidate maps can have different gaps between their bound and
their actual error.

## Attribution

This project is independently written and inspired by Teerth Sharma's
[*π₀ Does Not Lie*](https://arxiv.org/abs/2612.32432) and
[Caustic](https://github.com/teerthsharma/caustic).
The count-based certificate is Sharma's idea. Distance-compatibility graphs and
clique-based robust matching are established in registration literature, e.g.
[TEASER](https://arxiv.org/abs/2001.07715) and
[MAC](https://arxiv.org/abs/2305.10854).
The investigation here is whether an efficiently computed combined count can serve
as an informative inference-time certificate and selection objective for learned
visual matching. Novelty and real-world effectiveness are **unestablished**.

## Learned RGB-D pilot
See [docs/RGBD_PILOT.md](docs/RGBD_PILOT.md) for setup and benchmark protocol.

[Preliminary GPU results and limitations](docs/PILOT_RESULTS.md).

## Held-out point-cloud benchmark

The residual certificate handles partial overlap and repeated targets. It
bounds how many tentative matches any rigid transform could support. The
[fragment benchmark protocol](docs/FRAGMENT_BENCHMARK.md) tests it on
pretrained FCGF correspondences from 3DMatch and 3DLoMatch, with descriptor
confidence, mutual matching and rigid verification controls.

The [held-out results](docs/FRAGMENT_RESULTS.md) cover 2,373 fragment pairs and
7,119 candidate maps. The clique witnesses tightened every pair-based bound.
They improved low-overlap failure ranking over descriptor margin, while
candidate selection gave mixed pose outcomes.

[Certificate-guided mutual-neighbor RANSAC](docs/MUTUAL_RANSAC.md) improved
low-overlap pose success from 39.41% to 43.84% by rejecting incompatible
triplets and drawing replacements within the same three-point fit cap.

The [matched-runtime benchmark](docs/TIMED_RANSAC.md) raised low-overlap
pose success from 37.69% to 43.15% at roughly 2.8 ms median verification time
by preserving the triplet filter and skipping redundant clique packing.

The [adaptive refit benchmark](docs/ADAPTIVE_RANSAC.md) measured 44.00%
on-time pose success versus 43.64% for runtime-matched fixed screening
across two runs at a 2.90 ms verification deadline.

The [native adaptive refit](docs/DEADLINE_REFIT.md) reached **44.49%**
on-time success with **zero observed 2.90 ms deadline misses** across
7,536 verifications. Median verification fell to 1.047 ms.

The [extended-search benchmark](docs/EXTENDED_SEARCH.md) scored more
certificate-compatible hypotheses with zero observed misses under the
conservative margin. On-time pose success stayed close to the paired
baseline.

The [hypothesis-ranking benchmark](docs/HYPOTHESIS_RANKING.md) added
residual quality to the inlier count. It reached **45.45% on-time pose
success** versus 44.43% for the paired control on low-overlap pairs.
Across 7,536 verifications it recorded **zero 2.90 ms deadline misses**,
with 1.061 ms median and 1.947 ms maximum verification.

The [failure audit and wider match benchmark](docs/FAILURE_AUDIT.md)
found a correct search candidate in 1,995 of 4,111 failed trials.
Using 512 FCGF query matches raised on-time pose success to **49.64%**
versus 45.46% for the paired 256-match control. It recorded **zero
2.90 ms verification misses** in 7,536 trials. Median verification
was 1.092 ms and the maximum was 2.857 ms.

[On-demand certificate checks](docs/DENSE_STREAM_SEARCH.md) with 768 FCGF
matches reached **50.76% on-time pose success** versus 49.42% for the paired
512-match control. The 768-match verifier recorded **zero 2.90 ms misses**
in 7,536 trials, with 1.134 ms median and 2.481 ms maximum verification.
Median matching plus verification was 4.761 ms.

The [three-finalist audit and reranking benchmark](docs/REVERSE_FINALIST_RANK.md)
found a correct seed among the finalists in 530 of 3,711 failed trials.
Checking the top four descriptor choices raised on-time pose success to
**50.96%**, versus 50.45% for the paired control, with **zero 2.90 ms
verification misses** in 7,536 trials. The reverse-direction bonus recorded
50.80% and one miss.

The [expanded shortlist benchmark](docs/SHORTLIST_EXPANSION.md) reserved
six slots for forward scoring and six for alternate-match evidence.
With one alternate-match refit, it reached **52.04% on-time success**
versus 49.60% for the paired control, with **zero observed 2.90 ms misses**
in 7,536 trials. Median verification was 1.048 ms.
