# lean/ : machine-checked mathematics

Lean 4 + Mathlib proofs of the exact-arithmetic statements in
[`docs/MATH.md`](../docs/MATH.md) and the preprint's conflict-certificate
proposition. The project has no `sorry`, `admit` or user-defined axioms;
`scripts/check_lean.py` builds all modules and checks every theorem's axiom
list.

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

* `Shomei/Geometry.lean` — Euclidean distance implication behind the conflict
  test: two residual inliers have pairwise distance discrepancy at most
  `2 * ε`; a conflict rules out both being inliers; an all-inlier triple passes
  all three checks and a conflicting triple is not all inliers.
  The rigid motion is modeled as a linear isometry plus a translation on a real
  normed space.
* `Shomei/Certificate.lean` — clique-packing bound (an independent set has
  `|S| + ∑ (|A| - 1) ≤ n` for any vertex-disjoint clique family), the residual
  certificate outlier/inlier bounds, the collision floor
  `n - |image(a)| ≤ errors` (and its subset version), the combined witness
  `|W| + |R| - |image(a|R)| ≤ errors` for disjoint not-both-correct pairs plus
  the collision floor on remaining vertices, and the fixed-order incumbent skip
  rule.
* `Shomei/Sampling.lean` — ordered distinct-triple counts `M(M-1)(M-2)` and
  `I(I-1)(I-2)`, the all-inlier sampling probability `P₃`, the identity
  `P(inlier | survive) = P₃ / a` when every all-inlier triple survives, and the
  concrete exact-arithmetic statement that all-inlier triples survive conflict
  screening.

## What is not covered

The statements are in exact real arithmetic and concern the idealised
correspondence model (single rigid motion, residual bound `ε`, injective
ground-truth IDs where collisions are used). The formalization does not cover
the floating-point slack `64u max(...)`, greedy packing optimality, the Python/C
implementations, descriptor matching, or any empirical benchmark claim. The
preprint's `docs/MATH.md` section 4 remains the reference for the assumptions
and limits.
