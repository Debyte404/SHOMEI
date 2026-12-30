# docs/ - the written and measured record

This directory holds the paper, the claim ledger, the evidence record and the
experiment documents. The short answer to "where is a number from?" is:

1. [CLAIMS.md](CLAIMS.md) - current canonical quantitative claims and the
   evidence section that backs each one.
2. [EVIDENCE.md](EVIDENCE.md) - current position, measurement details, result
   files, corrections and verification commands.
3. [CRITIQUE.md](CRITIQUE.md) - adversarial audit: what survived, what is not
   established, fixes from the code audit and open falsifiers.
4. [paper/SHOMEI.pdf](paper/SHOMEI.pdf) - the preprint; source in
   [paper/main.tex](paper/main.tex), with [paper/README.md](paper/README.md) for
   building and checking it.

## Current records

| File | What it is |
|---|---|
| [CLAIMS.md](CLAIMS.md) | Canonical claims with exact values and EVIDENCE section pointers. |
| [EVIDENCE.md](EVIDENCE.md) | Measurement ledger: protocol, per-study tables, result paths, corrections, limits and reproduction commands. |
| [CRITIQUE.md](CRITIQUE.md) | Self-audit of claims, code-audit findings, superseded runs and active falsifiers. |
| [FUTURE_WORK.md](FUTURE_WORK.md) | Open research leads, starting with orientation/free-space verification for the MIT study failure. |
| [MATH.md](MATH.md) | Certificate assumptions, proof outline and limits. |
| [EXTERNAL_BASELINE.md](EXTERNAL_BASELINE.md) | Open3D 0.20 RANSAC/FGR comparison on the same matches and deadline. |
| [UNSEEN_SCENES.md](UNSEEN_SCENES.md) | Training-split FPFH transfer check. |
| [BLIND_ETH.md](BLIND_ETH.md) | Label-blind external ETH evaluation and single-CPU solver comparison. |
| [BLIND_FCGF.md](BLIND_FCGF.md) | Label-blind low-overlap FCGF replication on ETH3D RGB-D sequences. |
| [FCGF_FIXED_CAP.md](FCGF_FIXED_CAP.md) | Equal-fit and equal-prefix FCGF replay, with cable and bench failure analysis. |
| [BLENDER_ROOM.md](BLENDER_ROOM.md) | Controlled Blender room with two rendered views, procedural textures and normal maps and ground-truth-pose overlays. |
| [PAIRED_RESULTS.md](PAIRED_RESULTS.md) | Timed 768-query protocol and headline comparison. |
| [FRAGMENT_BENCHMARK.md](FRAGMENT_BENCHMARK.md), [FRAGMENT_RESULTS.md](FRAGMENT_RESULTS.md) | Fragment bound audit and candidate selection. |
| [FAILURE_AUDIT.md](FAILURE_AUDIT.md) | Failure replay and ranking/width development checks. |
| [../lean/README.md](../lean/README.md) | Lean 4 formalization, theorem scope and build instructions. |

## Earlier experiment documents

The chronological design record, kept for provenance rather than as headline
claims, is [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md),
[MUTUAL_RANSAC.md](MUTUAL_RANSAC.md), [TIMED_RANSAC.md](TIMED_RANSAC.md),
[ADAPTIVE_RANSAC.md](ADAPTIVE_RANSAC.md), [DEADLINE_REFIT.md](DEADLINE_REFIT.md),
[EXTENDED_SEARCH.md](EXTENDED_SEARCH.md),
[DENSE_STREAM_SEARCH.md](DENSE_STREAM_SEARCH.md),
[HYPOTHESIS_RANKING.md](HYPOTHESIS_RANKING.md),
[REVERSE_FINALIST_RANK.md](REVERSE_FINALIST_RANK.md),
[SHORTLIST_EXPANSION.md](SHORTLIST_EXPANSION.md),
[RGBD_PILOT.md](RGBD_PILOT.md) and [PILOT_RESULTS.md](PILOT_RESULTS.md).

## Verification map

| Command | What it checks |
|---|---|
| `python -m scripts.verify_paired_results` | 768-query passes, outcomes, paired gains and report summaries. |
| `python -m scripts.verify_open3d_calibration` | Pooled Open3D dev calibration caps and summaries. |
| `python -m scripts.verify_external_baseline` | Open3D held-out passes and pooled table. |
| `python -m scripts.verify_unseen_scenes` | Unseen-scene pairs, passes and pooled table. |
| `python -m scripts.verify_blind_archive` | ETH trial coverage, deadlines, per-sequence outcomes and aggregate results from archived errors. |
| `python -m scripts.verify_claims` | CLAIMS/EVIDENCE cross-references and canonical values against records. |
| `python -m scripts.fcgf_fixed_cap score --directory results/blind_fcgf_fixedcap` | Re-scores the fixed-cap FCGF archive after verifying its labels commitment and artifact hashes. |
| `python -m docs.paper.tools.check` | Checks of LaTeX table entries, citation keys and geometric bounds. |
| `python -W error::RuntimeWarning -m unittest discover -s tests` | Package, native binding, evidence and Lean-source hygiene tests. |
| `python scripts/check_lean.py` | Lean 4 build, no `sorry`/`admit`/user axioms, standard axioms only. |

The standard-library verifiers and `docs.paper.tools.check` need only Python.
The ETH archive checker and the full `.venv` test suite need NumPy (and the native Windows DLL for the
native tests); `scripts/check_lean.py` needs Lean 4, Mathlib and `lake`.
