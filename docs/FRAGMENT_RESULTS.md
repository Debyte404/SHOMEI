# Held-out fragment results

SHOMEI's residual certificate was most useful for ranking registration risk and
ruling out high-consensus claims. Using it alone to select an alternative
correspondence map made small changes to match quality. Mutual-neighbor RANSAC
had the highest pose success in both splits among the tested methods.

The GPU run covered 1,117 3DMatch pairs and 1,256 3DLoMatch pairs across all seven
held-out scenes, with three complete FCGF candidate mappings per pair.
The two lists share 81 scene/source/target combinations. The 2,373 entries
therefore cover 2,292 distinct fragment pairs. Each column below counts
the entries on its own list. The later timed comparisons use 3DLoMatch alone.
The [benchmark protocol](FRAGMENT_BENCHMARK.md) defines the 0.10 m inlier
threshold and the 15°/0.30 m pose-success criterion.

## Bound tightness and failure ranking

| Metric | 3DMatch | 3DLoMatch |
|---|---:|---:|
| Candidate maps | 3,351 | 3,768 |
| Reference outlier rate | 73.90% | 94.49% |
| Mean certified outlier rate, disjoint pairs | 36.09% | 47.07% |
| Mean certified outlier rate, disjoint cliques | 63.63% | 84.69% |
| Maps proved incapable of 25% inliers by disjoint cliques | 990 | 3,552 |
| Spearman correlation with reference outlier rate, cliques | 0.957 | 0.568 |
| Spearman correlation with reference outlier rate, descriptor margin | 0.706 | 0.199 |
| Baseline pose failure at 50% retention, ranked by cliques | 2.06% | 52.05% |
| Baseline pose failure at 50% retention, ranked by descriptor margin | 6.98% | 65.76% |

Clique packing strictly tightened all 7,119 pair-packing bounds. Both the
reference pose and the fitted RANSAC poses respected every clique bound.
The 25% support test rejected zero maps using disjoint pairs and 4,542 using
cliques. The latter exclusions follow from the geometry of the tentative pairs
and hold for any single rigid pose at the chosen tolerance.

In 3DMatch, disjoint pairs had slightly lower pose failure than cliques at
50% retention (1.61% versus 2.06%). At that coverage, the low-overlap split
had 55.28% failure with disjoint pairs and 52.05% with cliques. The figure
shows pose failure for raw FCGF with RANSAC after ranking whole fragment pairs
and retaining the lowest-risk fraction.

![Risk versus coverage on the two held-out splits](../results/fragment_heldout_full/risk_coverage.png)

## Candidate selection and registration

| Method | 3DMatch inlier rate | 3DMatch pose success | 3DLoMatch inlier rate | 3DLoMatch pose success |
|---|---:|---:|---:|---:|
| Fixed FCGF + uniform RANSAC | 26.07% | 83.89% | 5.64% | 29.38% |
| Descriptor-margin selection | 26.03% | 83.62% | 5.35% | 27.47% |
| Collision-count selection | 26.30% | 84.96% | 5.69% | 28.34% |
| Disjoint-pair selection | 26.63% | 84.78% | 5.60% | 28.90% |
| Disjoint-clique selection | 26.79% | 84.87% | 5.68% | 28.90% |
| Largest fitted RANSAC consensus | 26.89% | 86.12% | 5.72% | 33.04% |
| Fixed FCGF + mutual-neighbor RANSAC | 26.07% | 86.93% | 5.64% | 39.25% |
| Fixed FCGF + spectral RANSAC | 26.07% | 85.59% | 5.64% | 38.14% |

Inlier rates score complete candidate mappings. The mutual and spectral
controls change the sampling pool used by RANSAC. The mutual pool retained
39.37% and 27.28% of queries, with 46.00% and 12.24% reference inlier precision
in the two splits. The spectral pool retained 25% in both splits, with 66.08%
and 17.79% inlier precision. The 0.90 ratio test retained 0.45% and 0.08% of
queries, leading to 10.47% and 0.00% pose success under this setup.

Relative to fixed FCGF, clique selection improved mean correspondence inlier
rate in seven of seven 3DMatch scenes and five of seven 3DLoMatch scenes.
Within pairs it correctly ordered differing-inlier candidates 71.08% and
59.50% of the time, counting ties as half a correct ordering. The largest
low-overlap loss was pair 9→24 in `sun3d-home_at-home_at_scan1_2013_jan_1`.
Clique selection reduced reference inliers from 28 to 16 out of 256, and pose
error rose from 7.16°/0.08 m to 32.07°/0.81 m.

## Cost and reproducibility

- At 256 queries, the median certificate cost was about 4.7 ms per map, and the
  median uniform fit cost was 5.3 ms per map. The full cached-feature benchmark
  took 124 s on the RTX 4060 Laptop GPU and i7-14650HX host with PyTorch
  2.10.0+cu130 and NumPy 2.5.5.
- The fixed-order pruning replay could skip 58 of 4,746 alternative fits.
  It preserved all winning candidates. With certificate overhead, the replay
  estimates about 57% more verification time than exhaustive RANSAC under
  this trial budget.
- Synthetic CPU profiling over 20 seeds gave median certificate times of
  0.44, 1.70, 5.15, 21.00 and 77.71 ms for 64, 128, 256, 512 and 1,024 queries.
- The original 224-pair sample's clique-selected inlier counts matched the full
  GPU run on all overlapping pairs. A CPU replay of the sample reproduced
  every bound and reference inlier count. One of 672 fitted consensus counts
  differed across devices, and candidate pose success flags were identical.

These results describe the seven held-out scenes, frozen descriptors, candidate
family, and tolerances in this experiment. The full run includes the original
sample, so the two runs measure coverage of the same test scenes. The evidence
supports failure triage and certified upper limits on consensus. Using the
certificate as a standalone repair policy produced mixed pose outcomes.

- [Full per-pair report](../results/fragment_heldout_full/report.json)
- [Full candidate CSV](../results/fragment_heldout_full/candidates.csv)
- [Initial 224-pair report](../results/fragment_heldout/report.json)
- [CPU scaling data](../results/fragment_heldout_full/certificate_scaling.json)
