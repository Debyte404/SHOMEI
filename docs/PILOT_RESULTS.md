# Phase 1 preliminary GPU results

Hardware: RTX 4060 Laptop GPU, PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130.
Epsilon = 0.03 m, seed = 42, maximum 128 constructed reference IDs per pair.
Mean accuracy below is unweighted over each frame pair, not over all IDs.

| Selector | Redwood (10 pairs) | Fountain (93 pairs) |
|---|---:|---:|
| Fixed ResNet layer2 | 96.25% | 54.64% |
| Confidence margin | 97.81% | 59.57% |
| Count only | 98.67% | 65.81% |
| Geometry only | 98.67% | 66.56% |
| Combined SHOMEI | 98.67% | 65.36% |
| Fixed multiscale | 98.67% | 64.42% |
| Greedy one-to-one assignment | 98.13% | 59.93% |

- On Fountain, the combined certificate is strictly tighter than count-only in
  407 of 558 candidate mappings; zero measured violations of the bound among
  these 558 (or 60 Redwood mappings). This demonstrates a conditional witness
  on learned-model predictions, not universal correctness.
- Combined selection wins/ties/loses against layer2 on 81/11/1 Fountain pairs.
  Against count-only, 7/78/8; against geometry-only, 8/73/12.
- The combined selector is **not** better on average than either certificate
  ablation on the expanded Fountain sample. A tighter lower bound does not
  guarantee better candidate ranking; a negative result is useful evidence.
- A single severe failure occurred for pair 29->32: baseline 28.125% accuracy,
  combined selector 7.03125%. Save and analyze rather than drop it.
- These two small scenes plus oracle-projected matches are not an independent
  real-world benchmark; the physical correctness of Fountain reference IDs is
  approximate. The next stage is a held-out multi-scene learned point-descriptor
  benchmark, partial overlap handling and geometric verification baselines.
  Do not claim novelty, universal improvement or publication readiness.

Reproducible raw evidence: results/redwood_gpu/report.json and candidates.csv;
results/fountain_gpu_full/report.json and candidates.csv. The 12-pair
Fountain pilot is preserved separately. A dependency snapshot is in
requirements-lock-windows.txt (use the official cu130 index for torch).
