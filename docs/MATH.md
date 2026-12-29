# Certificate assumptions and witness proof

For each of `n` tentative correspondences, let `p[i]` be the source position and
`b[i]` the proposed target position. A single rigid motion `T(x) = Ux + t`
has a proper rotation `U` and translation `t`. For a common tolerance
`ε ≥ 0`, correspondence `i` is a **residual inlier** if
`‖T(p[i]) − b[i]‖ ≤ ε`. This definition makes sense even if the source has
no true counterpart.

**Identity correctness** requires a separate model. Let `a[i]` be the predicted
target ID (written `a_ID(i)` in the paper), `q` the array of target positions and `b[i] = q[a[i]]`. Assume a
true assignment `g` exists on all queries and is injective. A prediction is
correct if `a[i] = g[i]`. To use geometry to rule out identity correctness,
assume also that all correct predictions are residual inliers under one common
pose. The certificate cannot establish either assumption.

## 1. Collision floor (Caustic)

For each target ID receiving `s > 0` predictions, injectivity allows at most one
correct prediction. Summing the other `s − 1` predictions over the occupied
IDs gives Sharma's [answer-collapse bound](https://arxiv.org/abs/2612.32432)
(Theorem 5).

```
L_collision = n − |image(a)| ≤ number of wrong IDs.
```

This count needs no geometric assumption. It also holds on any subset of the
queries, with both terms restricted to that subset.

## 2. Geometric conflict

Write `e[i] = b[i] − T(p[i])`. For distinct indices `i, j` we have
`b[i] − b[j] = U(p[i] − p[j]) + e[i] − e[j]`. If both are residual inliers,
length preservation and the reverse triangle inequality give

```
| ‖p[i] − p[j]‖ − ‖b[i] − b[j]‖ |
    ≤ ‖e[i] − e[j]‖ ≤ ‖e[i]‖ + ‖e[j]‖ ≤ 2ε.
```

Only a discrepancy **strictly greater** than `2ε` creates a geometric conflict.
It excludes simultaneous residual inliers under any pose. Under the additional
identity assumptions, at least one predicted ID must then be wrong. Shared
target IDs also preclude two correct identities, even if geometry is silent.

## 3. Disjoint combined witness

In the identity model, join two distinct predictions if they conflict
geometrically or share a target ID. Let `W` be any matching in this graph
and `R` the vertices left after removing both endpoints of every chosen edge.
Each edge forces at least one error. Section 1 bounds additional errors on
`R`. The disjoint sets of vertices justify adding the two terms.

```
L(W) = |W| + |R| − |{a[i] : i in R}| ≤ number of wrong IDs.
```

The function `certify` returns the best bound among several greedy matchings
and the empty matching. The latter gives exactly the original collision
floor. The returned witness need not be optimal. Every set of errors covers
all conflict edges, so the minimum vertex cover size is another lower bound.
Computing that minimum is NP-hard on general graphs. Constructing the full
distance matrices for the greedy method costs quadratic time and space.

## 4. Limits that matter

- Occlusions, missing targets and ambiguous IDs can invalidate the injective
  assignment assumption. Section 5 uses geometry alone in this setting.
- An understated residual bound can make an identity certificate unsound.
  Changing the tolerance in a residual certificate changes the definition
  of an inlier.
- Distances can be preserved by a wrong permutation of symmetric points.
  Choosing a smaller lower bound can therefore increase the actual error
  count. See the square rotation example in `tests/test_certificate.py`.
- For edge lengths `dp` and `dq`, the implementation raises the threshold by
  `64u max(1, dp, dq)`, where `u` is the binary64 spacing at one. This guard
  reduces sensitivity to roundoff. The proof uses exact distances and
  supplies no interval guarantee for computed values.

## 5. Residual certificates for partial overlap

With `ε = 2 cm`, two source points 4 cm apart can both be inliers at the
same target, their midpoint. The distance discrepancy equals `2ε`. Counting a repeated
ID as an outlier would give an unsound residual bound.

Use only geometric conflicts from section 2. The inliers of any one pose
form an independent set. Each nonempty clique `C` can contain at most one
inlier, so it contributes at least `|C| − 1` outliers. Summing over any
vertex-disjoint family of such cliques gives a lower bound `L` on outliers
and an upper bound `n − L` on consensus. An empty family gives zero, as
does every packing when `n < 2`.

The function `certify_residuals` compares a greedy matching and two greedy
clique packings, returning the highest total and its witness groups. The
ordering affects tightness. Different candidates can have different gaps
between their certified and actual outlier counts.

In a fixed-order search maximizing the number of supported pairs, a later
candidate with `n − L ≤ s` cannot strictly improve an incumbent of support
`s`. Skipping it preserves the winner when ties keep the incumbent. This
argument does not cover a weighted ranking, a tie-break by residual cost,
or the accuracy of the estimated pose.

### Sampling before fitting

Fix a pose and a pool of `M ≥ 3` matches with `I` residual inliers. Condition
three independent uniform draws on their indices being distinct. All ordered
triples of distinct indices then have equal probability. Counting them gives

```
P₃ = I(I − 1)(I − 2) / (M(M − 1)(M − 2)).
```

The numerator vanishes for `I < 3`. Every all-inlier triple passes the three
exact conflict tests, so if a fraction `a > 0` of distinct triples survives,
the all-inlier fraction among survivors is `P₃ / a`. Here `a` denotes a
fraction, separate from the ID map in section 1. For `M < 3` there is no
distinct triple, and for zero survivors no conditional fraction exists.
Degeneracy checks and the quality of the fitted pose fall outside this count.

## 6. Machine-checked statements

The [Lean development](../lean/README.md) proves the geometric implications
over real normed spaces, the finite counting inequalities and the sampling
identities as rational equalities. Run `python scripts/check_lean.py` to
build the project, scan the sources and check the axiom reports of all
25 theorems. The main results in the `Shomei` namespace are

- `collision_floor` and `collision_floor_on_subset` for section 1,
- `distance_discrepancy_le_of_inliers` for section 2,
- `combined_witness_bound` and `combined_witness_bound_of_pose` for section 3,
- `clique_packing_bound`, `rigid_inlier_upper_bound`,
  `residual_certificate_outlier_bound` and
  `skip_candidate_of_certificate_bound` for section 5,
- `all_inlier_probability`, `all_inlier_triple_survives_conflict_screen` and
  `screening_conditional_fraction` for sampling.

The proofs do not cover the implementation, greedy tightness or benchmarks.
