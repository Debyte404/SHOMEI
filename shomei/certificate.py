"""Conditional deterministic lower bounds; no correspondence answer key is used.

The certificate assumes a single rigid transform and unique true target IDs,
with Euclidean residual <= epsilon for every correct correspondence.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np


@dataclass(frozen=True)
class Certificate:
    n: int
    distinct: int
    collision_bound: int
    geometry_pair_bound: int
    combined_bound: int
    witness_pairs: tuple[tuple[int, int], ...]
    residual_collision_bound: int
    strategy: str

    @property
    def rate(self) -> float:
        return self.combined_bound / self.n if self.n else 0.0


def _greedy_pairs(conflict: np.ndarray, order: np.ndarray) -> tuple[tuple[int,int], ...]:
    used = np.zeros(len(conflict), dtype=bool)
    pairs = []
    for i in order:
        if used[i]:
            continue
        options = order[conflict[i, order] & ~used[order]]
        if len(options):
            j = int(options[0])
            used[int(i)] = used[j] = True
            pairs.append((int(i), j))
    return tuple(pairs)


def _residual_duplicates(pred: np.ndarray, pairs: tuple[tuple[int,int], ...]) -> int:
    keep = np.ones(len(pred), dtype=bool)
    for i,j in pairs:
        keep[i] = keep[j] = False
    residual = pred[keep]
    return len(residual) - len(np.unique(residual))


def _distance_matrix(points: np.ndarray) -> np.ndarray:
    delta = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.einsum("...i,...i->...", delta, delta))


def _geometric_conflicts(source: np.ndarray, matched_target: np.ndarray, epsilon: float) -> np.ndarray:
    return _distance_conflicts(_distance_matrix(source), _distance_matrix(matched_target), epsilon)


def _distance_conflicts(dp: np.ndarray, dq: np.ndarray, epsilon: float) -> np.ndarray:
    conflict = _distance_violations(dp, dq, epsilon)
    np.fill_diagonal(conflict, False)
    return conflict


def _distance_violations(dp: np.ndarray, dq: np.ndarray, epsilon: float) -> np.ndarray:
    if not np.all(np.isfinite(dp)) or not np.all(np.isfinite(dq)):
        raise ValueError("distance overflow; rescale inputs and epsilon consistently")
    # Approximate equality must not manufacture a witness.
    slack = 64 * np.finfo(float).eps * np.maximum(1.0, np.maximum(dp, dq))
    return np.abs(dp - dq) > 2 * epsilon + slack


@dataclass(frozen=True)
class ResidualCertificate:
    """Disjoint conflict witnesses for tentative pairs with a residual cutoff."""

    n: int
    pair_bound: int
    bound: int
    witnesses: tuple[tuple[int, ...], ...]

    @property
    def inlier_upper(self) -> int:
        return self.n - self.bound


def _greedy_cliques(conflict: np.ndarray, order: np.ndarray) -> tuple[tuple[int, ...], ...]:
    ordered = conflict[np.ix_(order, order)]
    remaining = np.ones(len(order), dtype=bool)
    cliques = []
    for start in range(len(order)):
        if not remaining[start]:
            continue
        remaining[start] = False
        common = ordered[start] & remaining
        clique = [int(order[start])]
        while (neighbors := np.flatnonzero(common)).size:
            member = neighbors[0]
            remaining[member] = False
            common &= ordered[member]
            clique.append(int(order[member]))
        if len(clique) > 1:
            cliques.append(tuple(clique))
    return tuple(cliques)


def _residual_conflicts(source, matched_target, epsilon: float) -> np.ndarray:
    return _distance_conflicts(*_residual_distances(source, matched_target, epsilon), epsilon)


def _residual_distances(source, matched_target, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(source, dtype=np.float64)
    q = np.asarray(matched_target, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape != q.shape:
        raise ValueError("source and matched target must have the same N x 3 shape")
    if not np.isfinite(epsilon) or epsilon < 0 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("coordinates and epsilon must be finite; epsilon >= 0")

    return _distance_matrix(p), _distance_matrix(q)


def _pack_residual_conflicts(conflict: np.ndarray) -> ResidualCertificate:
    degree = conflict.sum(axis=1)
    high_degree = np.argsort(-degree, kind="stable")
    low_degree = np.argsort(degree, kind="stable")
    pairs = _greedy_pairs(conflict, high_degree)
    best = pairs
    bound = len(pairs)
    for order in (high_degree, low_degree):
        cliques = _greedy_cliques(conflict, order)
        outliers = sum(len(clique) - 1 for clique in cliques)
        if outliers > bound:
            bound, best = outliers, cliques
    return ResidualCertificate(len(conflict), len(pairs), bound, best)


def certify_residuals(source, matched_target, epsilon: float) -> ResidualCertificate:
    """Bound the number of residual outliers under every single rigid pose.

    Both inputs are N x 3, one row per tentative match. Target points may
    repeat, and source points may have no corresponding point in the other scan.
    Every clique of k pairwise distance conflicts forces k - 1 outliers.
    """
    return _pack_residual_conflicts(_residual_conflicts(source, matched_target, epsilon))


def certify(source, target, pred_ids, epsilon: float = 0.0) -> Certificate:
    """Return a conservative number of necessarily wrong predicted IDs.

    source: N x 3 points; target: M x 3 candidate points; pred_ids: N integer indices.
    epsilon: *assumed upper bound* on residual of correct pairs under one rigid pose.
    This function cannot establish that the assumptions hold; caller must justify them.
    It treats exact discrete ID correctness, not arbitrary nearest-neighbor tolerances.
    """
    p = np.asarray(source, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    a = np.asarray(pred_ids)
    if p.ndim != 2 or p.shape[1] != 3 or q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("source and target must be N x 3 and M x 3")
    if len(a.shape) != 1 or len(a) != len(p) or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("pred_ids must be a length-N integer array")
    if not np.isfinite(epsilon) or epsilon < 0 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        raise ValueError("coordinates and epsilon must be finite; epsilon >= 0")
    if np.any(a < 0) or np.any(a >= len(q)):
        raise ValueError("invalid target ID")
    n = len(p)
    m = len(np.unique(a))
    base = n - m
    if n < 2:
        return Certificate(n,m,base,0,base,(),base,"collision")
    geometric = _geometric_conflicts(p, q[a], epsilon)
    duplicate = a[:,None] == a[None,:]
    np.fill_diagonal(duplicate, False)
    conflict = geometric | duplicate
    geom_order = np.argsort(-geometric.sum(axis=1), kind="stable")
    geo_pairs = _greedy_pairs(geometric, geom_order)
    candidates = [
        ("collision", ()),
        ("geometric_pairs", geo_pairs),
        ("conflict_pairs", _greedy_pairs(conflict, np.argsort(-conflict.sum(axis=1), kind="stable"))),
        ("conflict_pairs_low_degree", _greedy_pairs(conflict, np.argsort(conflict.sum(axis=1), kind="stable"))),
    ]
    # For any disjoint conflicting pairs, at least one error per pair. On the
    # remaining inputs, duplicates still force residual_n - unique_targets errors.
    # These two witnesses cover disjoint input sets, so their bounds can be summed.
    best_name, best_pairs = candidates[0]
    best = base
    best_residual = base
    for name, pairs in candidates[1:]:
        rem = _residual_duplicates(a, pairs)
        value = len(pairs) + rem
        if value > best:
            best_name, best_pairs, best, best_residual = name,pairs,value,rem
    return Certificate(n, m, base, len(geo_pairs), best, best_pairs, best_residual, best_name)


def choose_candidate(source, target, candidates: Mapping[str, np.ndarray], epsilon: float = 0.0,
                     baseline: str = "baseline"):
    """Select a candidate only when its certificate strictly beats the baseline.

    The candidate with the lowest certified lower bound need not have the fewest
    actual errors. This is an experimental selection heuristic, not a guarantee.
    """
    if not candidates or baseline not in candidates:
        raise ValueError("include a baseline candidate")
    reports = {name: certify(source,target,pred,epsilon) for name,pred in candidates.items()}
    winner = baseline
    for name, report in reports.items():
        if report.combined_bound < reports[winner].combined_bound:
            winner = name
    return winner, reports
