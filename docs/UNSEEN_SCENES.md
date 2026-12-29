# Unseen-scene check with FPFH descriptors

The earlier studies reuse one development scene (RedKitchen) and seven evaluation scenes
from the 3DMatch/OverlapPredator test split. Those eight scenes informed development, so
they cannot show transfer to scenes the project has not seen. This check uses scenes from
the **training split of the 3DMatch benchmark**, none of which appears in the eight test
scenes or in any earlier experiment here.

## Data and protocol

The preprocessed indoor training fragments are from the OverlapPredator 3DMatch release
(`data/predator-data.zip`, 2.5 cm voxelized fragments with fragment-to-world poses in
`*.info.txt`; pose convention was verified against the test `gt.log` records). The frozen
FCGF archive published with SC2-PCR covers only the eight test scenes, and FCGF feature
extraction needs MinkowskiEngine/WarpConvNet, which was not available on this Windows
host. This check therefore uses **FPFH** descriptors extracted with Open3D, following the
descriptor recipe used for the published FPFH NPZ files: 5 cm voxel downsample, normals
(radius 0.10 m, 30 neighbours), FPFH (radius 0.25 m, 100 neighbours, 33 dimensions),
L2-normalized for cosine matching. The recipe was verified on SC2-PCR's bundled RedKitchen
`cloud_bin_0_fpfh.npz`: the recomputed 33-d features had cosine similarity 0.999999
(median) to the distributed features. Descriptor extraction is a different descriptor
family than FCGF, so this is a transfer test of the matching/verification pipeline across
scenes *and* descriptor family, not a like-for-like FCGF replication.

**Scene rule (fixed before outcomes):** one scene per source family in the training
split, taking the scene with the most fragments per family (alphabetical tie-break).

| Source family | Scene | Fragments | Low-overlap pairs |
|---|---|---:|---:|
| 7-Scenes | `7-scenes-chess` | 57 | 104 |
| Analysis-by-Synthesis | `analysis-by-synthesis-apt2-luke` | 39 | 59 |
| BundleFusion | `bundlefusion-office3` | 75 | 60 |
| RGB-D Scenes v2 | `rgbd-scenes-v2-scene_05` | 22 | 73 |
| SUN3D | `sun3d-brown_cs_3-brown_cs3` | 68 | 29 |
| **Total** |  |  | **325** |

**Pair rule:** first 32 fragments per scene (all 22 for `rgbd-scenes-v2-scene_05`); all
fragment pairs `i < j`; source-to-target overlap is the fraction of source fragment points
whose nearest target fragment point is within 3 cm in the world frame; keep pairs with
overlap in [0.10, 0.30] (the 3DLoMatch range). This yields 325 pairs (1,950 trials per
method over three seeds and two passes). Each pass has 2,925 rows across all three methods.

**Matching and verification:** same protocol as the 768-query benchmark: feature seed 42,
up to 768 source queries per fragment pair, up to 5,000 target points, top-8 cosine
nearest neighbours, mutual-neighbor pool; the native method also receives the next three
descriptor choices. Methods receive identical matches and pools per trial. Budget 2.9 ms
per verification, seeds 42/43/44, two timing passes, methods rotated per pair/seed, cyclic
GC paused, 0.65 ms adaptive reserve / 1.75 ms native tail margin. Pose success requires
rotation error ≤ 15° and translation error ≤ 0.30 m **and** verification time ≤ 2.9 ms;
overruns are counted as failures and reported separately.

## Results (two passes pooled, 1,950 trials per method)

| Method | On time and correct | Rate | Over 2.9 ms | Median | Maximum | Match + verify |
|---|---:|---:|---:|---:|---:|---:|
| `native_shortlist_refit_large` | **624 / 1,950** | **32.00%** | 2 | **1.086 ms** | 3.086 ms | **1.977 ms** |
| `fast_filter` | 197 / 1,950 | 10.10% | 415 | 2.367 ms | 12.175 ms | 3.385 ms |
| `mutual` | 116 / 1,950 | 5.95% | 8 | 2.355 ms | 3.981 ms | 3.242 ms |

Per-scene on-time success (pooled passes):

| Scene | Pairs | Mutual | Fast filter | Native split shortlist |
|---|---:|---:|---:|---:|
| `7-scenes-chess` | 104 | 3.7% | 3.5% | 23.4% |
| `analysis-by-synthesis-apt2-luke` | 59 | 9.6% | 15.3% | 50.6% |
| `bundlefusion-office3` | 60 | 4.7% | 7.2% | 23.1% |
| `rgbd-scenes-v2-scene_05` | 73 | 9.1% | 21.2% | 45.0% |
| `sun3d-brown_cs_3-brown_cs3` | 29 | 1.1% | 1.1% | 10.9% |

Per-pass rates for the native method were 31.79% and 32.21%; for fast filter 10.05% and
10.15%; for mutual 6.05% and 5.85%. The native method had 0 and 2 overruns in the two
passes; fast filter (Python conflict-graph construction under the clock) had many overruns
in both passes.

## Interpretation and limits

- On these five training-split scenes with FPFH descriptors, the native split shortlist
  improves on-time success over both the Python mutual baseline and the Python fast filter,
  and does so in every scene. Its median verification time is 1.086 ms, compared with
  2.355 ms for mutual and 2.367 ms for the fast filter. The direction agrees with
  the FCGF test-scene results, but the descriptor family, scene set, pair mix and match
  quality differ; the numbers are not comparable to the 768-query FCGF table.
- Scenes are from the same 3D indoor RGB-D benchmark family (and the same fragment
  preprocessing release); they are unseen by this project but not an external dataset in a
  different sensor or environment. Scene counts per scene are unequal (29–104 pairs), and
  the pooled rate is trial-weighted.
- FPFH-only descriptor extraction could not be validated on the unseen scenes against the
  frozen FCGF features; the descriptor pipeline itself follows the SC2-PCR FPFH recipe and
  was checked against their RedKitchen NPZ as described above.
- Results are from one host (Windows, RTX 4060 Laptop GPU, i7-14650HX class) and two
  timing passes. The native kernel is serial. Timing on a general-purpose OS varies
  between runs, as in the earlier benchmarks. The 2.9 ms deadline is a soft budget.
- On-time pose success is this project's criterion, not official 3DMatch registration
  recall, and no claim of generalization to arbitrary scenes or sensors is made.

## Verify and reproduce

```sh
python -m scripts.verify_unseen_scenes
```

The standard-library verifier checks scene/pair/seed coverage, overlap ranges, pose labels,
per-trial timings and report totals, requires two distinct passes over identical pairs, and
prints the pooled table.

Reproduction (needs `data/predator-data.zip` from the OverlapPredator data release, the
project `.venv` with Open3D 0.20.0, and the Windows native scorer; FPFH features are
cached under `.cache/unseen_scenes/fpfh`):

```powershell
foreach ($destination in 'results/unseen_scenes', 'results/unseen_scenes_replay') {
    .\.venv\Scripts\python.exe -m shomei.unseen_scenes --output $destination --pause-gc
}
.\.venv\Scripts\python.exe -m scripts.verify_unseen_scenes
```

## Files

- [Pass 1 report](../results/unseen_scenes/report.json) ·
  [trials](../results/unseen_scenes/pairs.csv.gz) ·
  [selected pairs](../results/unseen_scenes/selected_pairs.csv)
- [Pass 2 report](../results/unseen_scenes_replay/report.json) ·
  [trials](../results/unseen_scenes_replay/pairs.csv.gz) ·
  [selected pairs](../results/unseen_scenes_replay/selected_pairs.csv)
- Implementation: [`shomei/unseen_scenes.py`](../shomei/unseen_scenes.py)
