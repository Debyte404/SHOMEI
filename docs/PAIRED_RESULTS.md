# Low-overlap registration with a shared match pool

The question is how often each verifier returns a usable pose within **2.9 ms**.
The [timing harness](../shomei/timed_benchmark.py) runs all seven methods on
the same scan pairs. The [first report](../results/review_768/report.json)
and [second report](../results/review_768_replay/report.json) include breakdowns
by scene and seed.

## Results

Each method ran 7,536 times. Medians pool the individual measurements from both
passes. The last column measures the median of each trial's matching time plus
its verification time. All times are milliseconds.

| Verifier | On time and correct | Rate | Late | Median | Maximum | Match + verify |
|---|---:|---:|---:|---:|---:|---:|
| Mutual RANSAC | 3,073 | 40.78% | 19 | 2.363 | 4.893 | 6.856 |
| Fast geometric filter | 3,697 | 49.06% | 19 | 2.360 | 5.630 | 6.830 |
| Certificate refit | 3,659 | 48.55% | 115 | 2.515 | 4.514 | 7.003 |
| Native filter | 3,669 | 48.69% | 0 | 1.115 | 2.565 | 5.601 |
| Native single winner | 3,719 | 49.35% | 0 | 1.163 | 2.080 | 5.652 |
| Native three finalists | 3,731 | 49.51% | 0 | 1.193 | 2.480 | 5.695 |
| Native split shortlist + refit | 3,884 | 51.54% | 1 | 1.088 | 4.745 | 5.606 |

**What changed the result?** The Python geometric filter alone gained 8.28
percentage points over the Python mutual baseline at similar median latency.
The native split shortlist gained 2.03 points over three native finalists.
The full 10.76-point improvement combines screening, native execution, alternate
matches, ranking and refitting. The study does not isolate the effect of each
change or compare against an optimized third-party RANSAC implementation.

On the same pair, seed and pass, the split shortlist recovered 1,022 trials
the baseline missed and lost 211 the baseline solved, for **811 net gains**.
It improved the pooled rate in each of the seven scenes. The two passes scored
51.59% and 51.49%. The lone overrun occurred on Hotel UC pair 16 → 50,
seed 42, in the first pass. The final refit stage occupied 3.97 ms of the
4.745 ms verification. This trial also failed the pose criterion.

See [EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md) for Open3D 0.20 correspondence RANSAC
and FGR on these same matches and deadline, and [UNSEEN_SCENES.md](UNSEEN_SCENES.md) for a
training-split transfer check with FPFH descriptors.

## How to interpret the numbers

- **Data.** RedKitchen served as a development scene. The other seven scenes
  contribute 1,256 distinct 3DLoMatch pairs. They were examined repeatedly
  during development. Pairs share fragments, and repeat timings reuse inputs.
  An independent evaluation would require fresh scenes.
- **Inputs.** Feature sampling uses seed 42 and frozen FCGF descriptors. Each
  source supplies up to 768 queries against up to 5,000 target points. Four
  pairs have fewer than 768 queries. All methods share the same forward
  matches and mutual pool. Finalist methods also use the next three descriptor
  choices. Reference poses are used for evaluation.
- **Budget.** Every pair runs with seeds 42, 43 and 44 in two passes. Method
  order rotates by pair and seed. The outer timer includes proposal sampling,
  scoring and refitting. Descriptor generation, loading, GPU matching and
  pre-generating random numbers are outside that timer. Search stops early
  to leave time for refinement and scheduling delays. The native methods
  reserve a 1.75 ms safety margin. This is a soft deadline on a general-purpose OS.
- **Scoring.** Matches use a 0.10 m inlier tolerance. Pose success requires
  rotation error ≤ 15° and translation error ≤ 0.30 m. An absent pose or
  verification time above 2.9 ms counts as a failure. A late incorrect pose
  counts once in the denominator and once in the separate late column.
- **Earlier runs.** The [shortlist study](SHORTLIST_EXPANSION.md) observed
  52.04% with zero misses. An earlier shared-input comparison
  ([pass one](../results/paired_768/report.json), [pass two](../results/paired_768_replay/report.json))
  observed 51.94% with two misses versus 40.98% for mutual RANSAC.
  The table above uses the repeat after input validation changes.
  Neither 53% nor a hard deadline guarantee is supported by these results.

## Verify the saved trials

Run from the repository root. Python's standard library can read the
[compressed first pass](../results/review_768/pairs.csv.gz) and
[compressed second pass](../results/review_768_replay/pairs.csv.gz).
The verifier recomputes on-time outcomes from the pose errors and clock
readings, checks coverage and pool sizes, and compares the totals with
each report. Pool sizes alone cannot establish match identity. The shared
input path in the harness provides that control.

```sh
python -m scripts.verify_paired_results
python -m scripts.verify_paired_results results/paired_768 results/paired_768_replay
```

To regenerate the chart, install `.[plot]` and run
`python -m scripts.plot_paired_results` in that environment.

## Run the timed benchmark

The recorded environment used Windows x64, Python 3.12, an Intel Core
i7-14650HX, an RTX 4060 Laptop GPU, NumPy 2.5.5 and PyTorch 2.10.0+cu130.
The [environment snapshot](../requirements-lock-windows.txt) lists versions.
The build requires Visual Studio x64 C++ Build Tools. The setup script uses
the project's `.venv` and installs the GPU dependencies. If you already have
a compatible environment, only the native build is needed.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1
powershell -ExecutionPolicy Bypass -File scripts/build_deadline_native.ps1
```

Obtain the pinned [pair metadata and features](FRAGMENT_BENCHMARK.md#reproduce)
with the following commands if absent. Full data and model weights stay outside Git.

```powershell
$revision = '8c78f125fc58d62ad7d149adf1fed43ed54937e4'
$dataRoot = 'data/overlap-predator'
New-Item -ItemType Directory -Force $dataRoot | Out-Null
curl.exe -fLsS "https://codeload.github.com/prs-eth/OverlapPredator/zip/$revision" -o "$dataRoot/source.zip"
Expand-Archive "$dataRoot/source.zip" $dataRoot
$metadata = "$dataRoot/OverlapPredator-$revision/configs/benchmarks"
.\.venv\Scripts\python.exe -m scripts.fetch_fragment_subset --metadata $metadata --output data/3DMatch-heldout-full.zip --max-pairs-per-scene 0
```

Run two passes on an otherwise idle machine. Outputs go to `.cache` to
preserve the published rows. The archived CSV files use lossless gzip
compression. The verifier also reads the raw CSVs written by the harness.

```powershell
$metadata='data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks'
$library='.cache/deadline_native/rigid_batch.dll'
foreach ($destination in '.cache/review_768', '.cache/review_768_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --shared-queries --bounded-samplers native_stream_768 native_alternate4 native_shortlist_refit_large --native-library $library --pause-gc --output $destination
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
}
.\.venv\Scripts\python.exe -m scripts.verify_paired_results .cache/review_768 .cache/review_768_replay
```
