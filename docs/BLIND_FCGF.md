# Label-blind low-overlap FCGF replication

The holdout uses public-reference sequences from the
[ETH3D SLAM dataset](https://www.eth3d.net/slam_datasets). These public-reference
sequences are held out here. They come from a
different acquisition than the earlier ETH outdoor laser scans. The four
sequences depict cable clutter, a mannequin, an outdoor bench and a laboratory.
The first two use Vicon trajectories. The last two use reference trajectories
from structure from motion. All four are separate from the SHOMEI development
scenes and the published 3DMatch splits for FCGF. These are derived registration
pairs. ETH3D's published benchmark evaluates camera trajectories.

## Fragments and pair selection

We start with up to 32 evenly spaced anchors per sequence. Each fragment fuses
five depth frames within about 0.24 s on either side of its anchor, using the
publisher's camera poses to express those frames in the middle frame's local
coordinates. We sample every other depth pixel, keep depths from 0.2 to 5 m,
and take centroids in 1 cm voxels. We use the pinhole intrinsics and metric depth
scale from the [ETH3D format specification](https://www.eth3d.net/slam_documentation).
Translations are linearly interpolated and rotations use SLERP, with a maximum
bracketing gap of 0.25 s and no extrapolation.

Each pair uses disjoint depth-frame sets. The earlier anchor supplies the
source. We retain pairs with 10–30% directed overlap inclusive. The fraction
counts source points with a target neighbour within 3 cm after reference
alignment. We select up to 120 eligible pairs per sequence by a fixed hash
ordering of the sequence and fragment IDs. Selection uses reference geometry
and pair IDs before any solver is evaluated. After selection, each solver
sees only fragment-local data. The roster, overlap audit and input
provenance are part of the [frozen protocol](../results/blind_fcgf/protocol.json).

## Descriptor and CPU protocol

The model is Choy's [frozen 5 cm, 32-dimensional FCGF checkpoint](https://huggingface.co/chrischoy/FCGF/resolve/a373c872980bdc2795394a56e7c30e27935867de/2019-08-16_19-21-47.pth).
We verified descriptor parity against 22,498 archived RedKitchen rows from
five fragments. The selected XYZ rows matched and the maximum absolute
descriptor difference was below 5e-7. The same checkpoint, voxelization
and inference implementation extract development and test descriptors,
using one occupancy input per voxel and normalized descriptor output.
The [descriptor validation record](../results/blind_fcgf/descriptor_validation.json)
lists the five fragment digests and the pinned 3DMatch split files. Recompute
it with `python -m scripts.check_fcgf_provenance --output .cache/fcgf/parity.json`
using a local upstream FCGF checkout at `.cache/fcgf/upstream` and the five
SC²-PCR++ feature members (including their raw points) in
`data/sc2-pcr-fcgf-members`.

We select settings using 80 RedKitchen 3DLoMatch pairs with seeds 45 and 46.
The scoring rule and grids for the six shared configurations follow the
[ETH experiment](BLIND_ETH.md). The matched native controls use the same
1.75 ms reserve at every budget. They compare screening on versus off with
twelve forward slots, and three versus twelve forward slots with screening
on. These comparisons share the fitting kernel, draw seeds and refit rule.
The unscreened policy uses a zero conflict matrix. The split shortlist and
the forward stream are separately calibrated comparison methods.

All methods run on one logical CPU with common 2.9, 10 and 30 ms wall-clock
targets. The shared CPU front end samples up to 768 source queries and
5,000 targets. Shared matching, feature extraction and pre-generated random
variates are excluded from verification. Exact timer boundaries, warmup
and call ordering follow the ETH experiment. The success thresholds are
15 degrees and 0.30 m. We freeze the protocol and predict with seeds 42,
43 and 44. Prediction produces poses and times before the scorer reads
the reference transforms. This makes prediction label-blind after the
reference-informed roster is frozen.

## Reproduction

The [archived trial report](../results/blind_fcgf/report.json) includes per-sequence
outcomes and matched native comparisons. From the repository root, with NumPy
installed, run:

```powershell
python -m scripts.verify_blind_archive --directory results/blind_fcgf
```

That check uses archived timings and derived pose errors. To recompute the
pose errors, rebuild the reference labels as shown below and stage them
alongside the archived records. Keep original RGB-D data and reference
transforms in ignored local directories.

The reference extraction uses SciPy 1.18.1 and Pillow 13.0.0. The descriptor
extractor needs PyTorch and the checkpoint. The timed run also uses psutil,
Open3D 0.20 and the [native DLL](DEADLINE_REFIT.md). Download the
`_mono.zip` and `_rgbd.zip` archives for the four sequences from the
ETH3D dataset page to `data/fcgf-holdout/eth3d`. Save the checkpoint at
`.cache/fcgf/2019-08-16_19-21-47.pth`. Use the PREDATOR archive from
[the earlier FPFH check](UNSEEN_SCENES.md), the pinned pair metadata from
[the fragment benchmark](FRAGMENT_BENCHMARK.md), and the upstream SC2-PCR
checkout specified in [the ETH instructions](BLIND_ETH.md). Use fresh output
paths, set its thread limits before launching Python, and choose one logical
CPU that is available for both timed stages.

```powershell
$work = '.cache/fcgf_holdout'
$metadata = 'data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks'
python -m shomei.blind_benchmark prep-fcgf-dev --archive data/predator-data.zip --metadata $metadata --output "$work/dev"
python -m shomei.fcgf_holdout_inputs --output "$work/test"
python -m shomei.fcgf_frozen --scan-root "$work/dev/scans" --output "$work/dev/features" --device cuda
python -m shomei.fcgf_frozen --scan-root "$work/test/scans" --output "$work/test/features" --device cuda
python -m shomei.blind_benchmark calibrate --profile fcgf --roster "$work/dev/roster.csv" --labels "$work/dev/labels.csv" --features "$work/dev/features" --feature-provenance "$work/dev/features/provenance.json" --sc2-checkout .cache/blind-sc2-upstream --cpu 4 --output "$work/calibration"
python -m shomei.blind_benchmark lock --calibration "$work/calibration/calibration.json" --roster "$work/test/roster.csv" --features "$work/test/features" --provenance "$work/test/provenance.json" --feature-provenance "$work/test/features/provenance.json" --overlaps "$work/test/overlaps.csv" --output "$work/protocol.json"
python -m shomei.blind_benchmark predict --roster "$work/test/roster.csv" --features "$work/test/features" --sc2-checkout .cache/blind-sc2-upstream --cpu 4 --lock "$work/protocol.json" --output "$work/scoring"
Copy-Item "$work/protocol.json","$work/test/roster.csv","$work/test/labels.csv" "$work/scoring"
Copy-Item "$work/dev/labels.csv" "$work/scoring/dev_labels.csv"
Copy-Item "$work/calibration/predictions.csv.gz" "$work/scoring/dev_predictions.csv.gz"
python -m scripts.verify_blind_benchmark --directory "$work/scoring" --write
```

The two extraction stages can also use the same CPU backend. A new timing
run can yield different calibration and deadline outcomes. Verification of
the archived poses uses the saved timings and the regenerated references.

The [fixed-cap replay](FCGF_FIXED_CAP.md) reuses the locked pair roster,
features and seeds. Its prediction step saves candidate poses before the
reference scorer runs. With the prepared cache and staged labels, reproduce it
from the repository root with:

```powershell
python -m scripts.fcgf_fixed_cap predict --output .cache/fcgf_fixedcap
python -m scripts.fcgf_fixed_cap score --directory .cache/fcgf_fixedcap
```
