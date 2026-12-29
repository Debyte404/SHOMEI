# Independent ETH evaluation

We used the 3DSmoothNet release of the ETH Laser Registration Dataset, including all
713 published pairs and the 132 scans they reference. Four seasonal sequences cover
two sites. We retained the published overlap selection and evaluated pose success
within 15 degrees and 0.30 m. The [dataset](https://projects.asl.ethz.ch/datasets/laser-registration/)
and [benchmark](https://github.com/zgojcic/3DSmoothNet) document the scans and pair
list. The [pinned evaluator](https://github.com/zgojcic/3DSmoothNet/blob/278a4be8c5c9f19f8b113d9e8478a08f66666eaa/evaluation/register2Fragments.m)
documents the direction of the reference poses. The [benchmark supplement](https://openaccess.thecvf.com/content_CVPR_2019/supplemental/Gojcic_The_Perfect_Match_CVPR_2019_supplemental.pdf)
defines the published positive pairs using greater than 30% overlap. We did
not recompute overlap or use a 3DLoMatch-style low-overlap slice.

## Protocol

- Development and test both use 5 cm voxels, normals estimated within 10 cm with
  up to 30 neighbours, and 33-dimensional FPFH within 25 cm with up to 100
  neighbours. The shared CPU front end samples up to 768 source and 5,000
  target descriptors, using feature seed 42. It finds cosine ranks and mutual
  nearest matches.
- Development takes 16 pairs per scene from the five earlier indoor 3DMatch
  FPFH scenes, with verifier seeds 45 and 46. At each budget we maximize the
  number of correct poses returned in time, then minimize deadline misses,
  the 95th-percentile time, and the grid setting in that order.
- The [lock](../results/blind_eth/protocol.json) records the calibration grid,
  chosen settings, test pair roster and feature digests, runtime environment,
  and hashes of the code and native library. The test invocation receives
  the roster, features, and lock. The scoring invocation receives reference
  poses after the prediction poses and timings are saved and hashed. The
  protocol is label-blind at execution time on public data.
  The [source manifest](../results/blind_eth/source_manifest.json) records
  unchanged transitive files from the original repository revision, captured
  before the test results were scored. The current runner also hashes them
  directly when it creates or checks a new lock. The archive preserves the
  [exact entry point used for measurement](../results/blind_eth/runner_at_measurement.py.txt).
- We tested 2.9, 10 and 30 ms verification budgets. The process has affinity
  to Windows logical CPU 4 and the Torch, OpenMP, and BLAS thread limits are
  set to one. We warm up on synthetic correspondences, pause cyclic garbage
  collection and shuffle trials deterministically within each pair. Timing
  includes solver-specific setup, fitting, and pose extraction. Shared
  matching, loading, result serialization, and SHOMEI's pre-generated random variates are outside
  the timed section. Every late call misses its deadline, with no forced
  interruption. Test seeds are 42, 43 and 44. SC2-PCR repeats its deterministic
  pose computation to sample timing variation.
- SHOMEI's split shortlist can use alternate matches. The native forward
  stream uses only top-ranked destinations. Both sample from reciprocal
  matches and score the full forward set. Open3D RANSAC uses the 0.9
  edge-ratio check and 0.999 confidence cutoff, with separate reciprocal and
  all-forward inputs. Open3D FGR uses reciprocal matches and varies its
  iteration cap. The [pinned upstream SC2-PCR](https://github.com/ZhiChen902/SC2-PCR/tree/19961eae0a4789442652bfd681589115dc6f0570)
  uses all forward correspondences and its stock 3DLoMatch settings with a
  calibrated seed ratio. All methods start from the same feature packet.

## Reproduction

The [report](../results/blind_eth/report.json) includes per-sequence and
paired outcomes. With NumPy installed, run `python -m scripts.verify_blind_archive` to reconstruct
the report from timing records and derived pose errors. For verification
against reference transforms, stage the archived files with the separately
rebuilt `labels.csv` and `dev_labels.csv`, then run
`python -m scripts.verify_blind_benchmark --directory .cache/blind/scoring`.
Raw transforms and point clouds stay local.

For a new timing run, install the NumPy, Open3D and PyTorch versions in the
lock, psutil for affinity, and the native library from
[the build instructions](DEADLINE_REFIT.md). Download the [ETH archive](https://share.phys.ethz.ch/~gsg/3DSmoothNet/data/ETH.rar)
to `data/eth-blind/ETH.rar` and extract it under `data/eth-blind/raw`.
Build the development features and obtain the PREDATOR archive from
[the earlier FPFH check](UNSEEN_SCENES.md). The output paths below must be fresh.
Choose one CPU available on your machine and use it throughout.

```powershell
python -m shomei.blind_inputs
python -m shomei.blind_benchmark prep-dev --output .cache/blind/dev-input
git clone https://github.com/ZhiChen902/SC2-PCR.git .cache/blind-sc2-upstream
git -C .cache/blind-sc2-upstream checkout --detach 19961eae0a4789442652bfd681589115dc6f0570
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
python -m shomei.blind_benchmark calibrate --roster .cache/blind/dev-input/roster.csv --labels .cache/blind/dev-input/labels.csv --features .cache/unseen_scenes/fpfh --sc2-checkout .cache/blind-sc2-upstream --cpu 4 --output .cache/blind/calibration
python -m shomei.blind_benchmark lock --calibration .cache/blind/calibration/calibration.json --roster .cache/blind/eth/roster.csv --features .cache/blind/eth/features --provenance .cache/blind/eth/provenance.json --output .cache/blind/protocol.json
python -m shomei.blind_benchmark predict --roster .cache/blind/eth/roster.csv --features .cache/blind/eth/features --sc2-checkout .cache/blind-sc2-upstream --cpu 4 --lock .cache/blind/protocol.json --output .cache/blind/scoring
Copy-Item .cache/blind/protocol.json,.cache/blind/eth/roster.csv,.cache/blind/eth/labels.csv .cache/blind/scoring
Copy-Item .cache/blind/dev-input/labels.csv .cache/blind/scoring/dev_labels.csv
Copy-Item .cache/blind/calibration/predictions.csv.gz .cache/blind/scoring/dev_predictions.csv.gz
python -m scripts.verify_blind_benchmark --directory .cache/blind/scoring --write
```

Measured time, the calibrated settings and deadline outcomes can differ
across executions. To recheck the saved outcomes, use the archived timing
records and pose predictions.
