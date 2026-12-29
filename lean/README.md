# lean/ : machine-checked mathematics

Lean 4 + Mathlib proofs of the exact-arithmetic statements in
[`docs/MATH.md`](../docs/MATH.md) and the preprint's conflict-certificate
proposition. The sources have no `sorry`, `admit` or user-defined axioms.
[`scripts/check_lean.py`](../scripts/check_lean.py) lists all 25 theorems,
checks that the manifest agrees with the declarations, builds the modules
and compares each theorem's `#print axioms` report with the allowed set
(`propext`, `Classical.choice`, `Quot.sound`).

## Build and check

```sh
cd lean
lake exe cache get      # fetch prebuilt Mathlib (first time only)
lake build
cd ..
python scripts/check_lean.py
```

Toolchain `leanprover/lean4:v4.37.0-rc2` and Mathlib `v4.37.0-rc2` are pinned
in `lean-toolchain` and `lake-manifest.json`. `.lake/` is build output and is
gitignored. Lean comes from [elan](https://github.com/leanprover/elan).
`scripts/check_lean.py` uses only the Python standard library and calls
`lake`; it prints `LEAN OK` when the build and axiom checks pass.

## Scope

* [Geometry](Shomei/Geometry.lean) has five theorems. Two residual inliers
  have pairwise distance discrepancy at most `2 * ε`. This rules out a
  conflict on any of the three edges of an all-inlier triple. Lean models the
  pose by a linear isometric equivalence and a translation on a real normed
  space. The proof applies in particular to proper rotations in three dimensions.
* [Certificate](Shomei/Certificate.lean) has twelve theorems, including the
  simplification theorem `mem_inlierSet`. An independent set satisfies
  `|S| + ∑ (|A| − 1) ≤ n` for every vertex-disjoint clique family. Lean uses
  natural subtraction, so an empty clique contributes zero. The inlier
  upper bound, outlier lower bound and incumbent skip rule apply to residual
  counts. The separate collision floor assumes an injective true assignment.
  The combined witness counts disjoint pairs that each force an identity
  error and adds the collision floor on the remaining indices. For geometric
  edges, `combined_witness_bound_of_pose` requires all correct assignments
  to be inliers under a common pose.
* [Sampling](Shomei/Sampling.lean) has eight theorems. Ordered triples of
  distinct indices number `M(M−1)(M−2)`, of which `I(I−1)(I−2)` are all
  inliers. The ratio `P₃` is a probability for uniform sampling when `M ≥ 3`.
  Lean treats division by zero as zero, so the rational identity also holds
  for smaller pools where no sampling distribution exists. The conditional
  fraction `P₃ / a` requires a positive survivor count and survival of every
  all-inlier triple. The latter is proved for exact conflict screening before
  degeneracy checks.

## What is not covered

The statements are in exact real arithmetic and concern the idealised
correspondence model (single rigid motion, residual bound `ε`, injective
ground-truth IDs where collisions are used). The formalization does not cover
the floating-point slack `64u max(...)`, greedy packing optimality, the Python/C
implementations, descriptor matching, or any empirical benchmark claim. The
preprint's `docs/MATH.md` section 4 remains the reference for the assumptions
and limits.
