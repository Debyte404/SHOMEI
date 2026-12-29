# Certificate assumptions and witness proof

Let P contain n source points, and Q be a target candidate set. An unknown correct
mapping R assigns a distinct target ID to every queried source point. The model
supplies a predicted ID a[i] for each source i.

Assume a single rigid motion T(x) = Ux + t (orthogonal U, det U = +1), and for every
correct prediction, the residual ||T(p[i]) - q[a[i]]|| is at most epsilon.
These assumptions are conditional; the certificate does not prove them.

## 1. Collision floor (Caustic)

For every target ID receiving s predictions, at most one prediction is correct
because R is injective. Thus at least s-1 are wrong. Sum over all ID groups:
L_collision = n - |image(a)|.

## 2. Geometric conflict

If both i and j are correct, let their residual vectors be e[i], e[j].
Then q[a[i]] - q[a[j]] = U(p[i] - p[j]) + (e[i] - e[j]).
The reverse triangle inequality and orthogonality give:

| ||q[a[i]] - q[a[j]]|| - ||p[i] - p[j]|| |
<= ||e[i] - e[j]|| <= ||e[i]|| + ||e[j]|| <= 2 epsilon.

A distance discrepancy greater than 2 epsilon proves at least one of the two
predicted IDs is wrong under the assumptions. A shared target ID is also a
contradiction under injectivity, even if the geometric test is silent.

## 3. Disjoint combined witness

Construct an undirected conflict graph with one vertex per predicted correspondence.
An edge means both endpoints cannot be correct. Any set of vertex-disjoint
conflict edges (a graph matching) forces at least one error per edge. If we remove
both endpoints of all chosen edges, the original collision argument can be applied
to the remaining vertices. The witness sets are disjoint, so we may add:

L(W) = |W| + |V_remaining| - |image(a restricted to remaining)|.

The implementation returns max(L(W)) over several greedy matchings including the
empty matching. It is never less than the original collision floor and every
returned lower bound has a constructive witness. It is NOT claimed optimal.
A minimum vertex cover of the full conflict graph is also a lower bound on the
error count and is NP-hard to compute for general graphs. The implemented greedy
method trades tightness for simplicity; distance computations are quadratic in n.

## 4. Limits that matter

- If identity assignments are not injective, L_collision can be unsound.
- Occluded or missing targets, point discretization, and ambiguous ground-truth
  definitions require a different premise or a formal treatment of unmatched points.
- The epsilon is not a free tuning parameter: it is an assumed residual bound for
  correct pairs. Understating uncertainty can create false certificates.
- Distances can be preserved by a wrong permutation of symmetric points.
- In fact choosing a lower certified error count can increase actual errors. The
  square rotation counterexample in tests/test_certificate.py exhibits this.
- No guarantee is claimed outside these assumptions; measurements of learned
  descriptors on real data are necessary.
- Floating-point arithmetic uses conservative roundoff slack but is not a machine-
  checked interval proof. The exact real-arithmetic statements of sections 1, 2,
  3 and 5, together with the sampling identities, are formalized in Lean 4 under
  `lean/`; see [the formalization README](../lean/README.md). That formalization
  does not cover the floating-point guard or implementation details.

## 5. Residual certificates for partial overlap

For tentative pairs `(p[i], b[i])` and any single rigid pose `T`, call a pair an
inlier if `||T(p[i]) - b[i]|| <= epsilon`. A source point may have no counterpart,
and several source points can be inliers at the same target coordinate. For
example, two source points 4 cm apart can each be within 2 cm of the same target.
The collision count can therefore exceed the actual number of residual outliers.

The distance implication in section 2 still holds. Form a graph containing
only edges with distance discrepancy greater than `2 epsilon`. Within a clique
of size `k`, simultaneous inliers are impossible for every pair, so at least
`k - 1` are outliers. Sum `k - 1` over vertex-disjoint cliques. This is a lower
bound `L` on the outlier count under every rigid pose, and `n - L` is an upper
bound on achievable consensus for the supplied correspondences.

`certify_residuals` takes the largest witness total among disjoint pairs and two
greedy clique packings. It returns the winning witness groups. Greedy order
affects tightness. A larger bound proves more outliers for that candidate, while
the gap between the bound and the true outlier count can differ across candidates.

In a fixed-order consensus search with incumbent support `s`, any later
candidate with `n - L <= s` cannot strictly improve the objective. It can be
skipped when ties keep the incumbent. This guarantee concerns the number of
tentative pairs supported by a pose. A pose with that support may still align
the wrong physical structures.

## 6. Machine-checked statements

The exact-arithmetic real statements are formalized with Lean 4 and Mathlib in
[`lean/`](../lean/README.md); `python scripts/check_lean.py` builds the project,
checks there is no `sorry`/`admit`/user `axiom`, and checks that every theorem
depends only on Lean's standard axioms. The main theorem names are:

- `Shomei.distance_discrepancy_le_of_inliers` and
  `Shomei.rigid_inlier_upper_bound` — section 2 and the preprint Proposition;
- `Shomei.collision_floor` and `Shomei.collision_floor_on_subset` — section 1;
- `Shomei.combined_witness_bound` and `Shomei.combined_witness_bound_of_pose` —
  section 3;
- `Shomei.residual_certificate_outlier_bound` and
  `Shomei.skip_candidate_of_certificate_bound` — section 5;
- `Shomei.all_inlier_probability`,
  `Shomei.all_inlier_triple_survives_conflict_screen` and
  `Shomei.screening_conditional_fraction` — the sampling paragraph.

The formalization is in real arithmetic; it is not a proof of the floating-point
implementation, of greedy tightness, or of any empirical result.
