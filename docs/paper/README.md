# SHOMEI preprint

[Read the paper](SHOMEI.pdf) · [LaTeX source](main.tex) · [References](refs.bib) · [Fixed-cap trials](fixed_work.csv)

The manuscript uses the Computer Graphics Forum journal layout from the
[Eurographics author package](https://www.eg.org/wp/wp-content/uploads/2024/12/egPublStyle-cgf.zip)
with `egpubl.cls` v3.96. The manuscript sets its own preprint header and footer.
No publication, acceptance, submission or journal license is implied.
The Eurographics style files retain their original notices.

## Build the PDF

From `docs/paper`, use a LaTeX installation with pdfLaTeX, BibTeX and the
`flushend` package.
All figures are supplied. These steps need no GPU, Blender or scan archive.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The result is `main.pdf`. The distributed copy is named `SHOMEI.pdf`.

## Check the measurements

From the **repository or extracted archive root**, run these two commands.
They use only the Python standard library.

```sh
python -m scripts.verify_paired_results
python -m docs.paper.tools.check
```

The first recomputes counts, gains, losses and timing statistics from the original two passes.
The second checks the matched native passes, fixed-cap comparison, scene deletion analysis,
threshold sweep and geometric bounds. It compares every LaTeX table row with the trial records
and checks for missing, unused or duplicate bibliography keys. Each fixed-cap row represents one pair and seed.
The suffixes `oracle`, `forward`, `ranked`, and `refit` indicate whether any
retained pose, the best forward score, the combined score winner, and the final
estimate respectively meet the pose thresholds. The `generated` columns apply the
same test to every valid fit before retention. The fixed-cap study has no clock.
All policies see a common stream, with at most 256 attempted fits. See the
[timing protocol](../PAIRED_RESULTS.md) for the separate timed study.

## Claims and evidence

The current claim ledger is [CLAIMS.md](../CLAIMS.md); the measurement record
is [EVIDENCE.md](../EVIDENCE.md); the adversarial audit is
[CRITIQUE.md](../CRITIQUE.md). The map of all documentation is
[docs/README.md](../README.md). `python -m scripts.verify_claims` checks the
claim/evidence cross-references and canonical values against the records.
Section 7 of the paper discusses the
[Open3D comparison](../EXTERNAL_BASELINE.md) and the
[FPFH transfer study](../UNSEEN_SCENES.md), then reports the
[label-blind ETH experiment](../BLIND_ETH.md). To reproduce the ETH table
from archived timing records and pose errors, install NumPy and run
`python -m scripts.verify_blind_archive`.
The [low-overlap FCGF replication](../BLIND_FCGF.md) uses the same CPU budgets
and compares screened and unscreened native controls on ETH3D. Verify it with
`python -m scripts.verify_blind_archive --directory results/blind_fcgf`.
The separate [fixed-cap replay](../FCGF_FIXED_CAP.md) records candidate poses
before reference scoring and checks the cable and bench outcomes. With the
prepared feature cache and staged local labels, rerun it with
`python -m scripts.fcgf_fixed_cap predict` followed by
`python -m scripts.fcgf_fixed_cap score`.

## Controlled Blender room figures

The two rendered-room figures in the results section are produced from the
[Blender room experiment](../../docs/BLENDER_ROOM.md). After running its scene
and registration scripts, rebuild the clean paper composites with
`python experiments/blender_room/make_paper_figures.py`.

## Machine-checked mathematics

The exact-arithmetic statements behind the conflict test, certificate bounds and
sampling counts are formalized in Lean 4 under `lean/`. See the
[Lean formalization README](../../lean/README.md) for the theorem list, pinned
toolchain and build commands. Building the proofs needs Lean 4 and Mathlib; the
standard-library checks above do not.

## Regenerate the figures and fixed-cap data

Run the following from the repository root. The diagram script needs the
optional plotting dependencies. It reads both timing passes and the fixed-cap CSV.

```sh
python -m docs.paper.tools.figures
```

To rerun the native experiment and recover the two illustrated pose pairs,
follow the [data and build instructions](../PAIRED_RESULTS.md#run-the-timed-benchmark)
first. They require the pinned pair lists, the full evaluation descriptor
archive, the GPU environment and the Windows x64 library. The input data and
precompiled binaries are excluded from the source bundle.

```powershell
.\.venv\Scripts\python.exe -m docs.paper.tools.fixed_work
.\.venv\Scripts\python.exe -m docs.paper.tools.replay
blender --background --factory-startup --python-exit-code 1 --python docs/paper/tools/render.py -- --final
```

The fixed-cap script writes `.cache/paper/fixed_work.csv`. The replay checks
the scalar angle and translation errors against the logged values before saving
the geometry for rendering. Exact replay can depend on hardware and library
versions. A different number of available fits or a skipped refit can change a pose.
The two illustrated pairs passed this check. The script does not reconstruct
the time history of the benchmark. Blender 5.3 Cycles renders one sphere per
sampled point. Orange indicates source and blue indicates target in the
rendered panels. Add `--draft` after the argument separator for previews in
`.cache/paper`. The final renders replace the JPEGs in `figures`.

## Repeat the matched native timing comparison

Use the same environment and data as for the original comparison. From the repository root:

```powershell
$metadata = 'data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks'
$library = '.cache/deadline_native/rigid_batch.dll'
foreach ($destination in '.cache/paper/native_review', '.cache/paper/native_review_replay') {
    .\.venv\Scripts\python.exe -m shomei.timed_benchmark --metadata $metadata --budget-ms 2.9 --reserve-ms 0.65 --tail-margin-ms 1.75 --shared-queries --bounded-samplers native_shortlist_refit_unscreened native_shortlist_refit_three native_shortlist_refit_forward native_shortlist_refit_large --native-library $library --pause-gc --output $destination
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

The recorded runs are under `results/native_review` and `results/native_review_replay`.
The timing harness also runs four standard controls alongside the matched policies.
Only the four matched native policies appear in the ablation table.
