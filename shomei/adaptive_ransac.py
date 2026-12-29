"""Certificate-screened adaptive hypothesis sampling for low-overlap matches."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .certificate import _distance_conflicts, _distance_violations, _residual_conflicts, _residual_distances
from .registration import (Pose, RansacResult, _draw_index, _hypothesis_batch, _refine_consensus, _sample_pool,
                           _score_pose, _solver_inputs, fit_rigid)


ADAPTIVE_METHODS = ("one_anchor", "mixed_anchors", "mutual_anchors", "mutual_local", "conditioned_triangles",
                    "conditioned_mutual", "adaptive_weighted", "confidence_adaptive", "reorder_support",
                    "reorder_alternate", "expand_pool", "expand_pool_local", "certificate_refit")
METHODS = ("mutual", "fast_filter", "unique_filter", "weighted_filter", "confidence_filter", *ADAPTIVE_METHODS)


def _compatible(samples, distinct, conflicts):
    a, b, c = samples.T
    return distinct & ~(conflicts[a, b] | conflicts[a, c] | conflicts[b, c])


def _triplet_keys(samples, pool_size):
    # Three distinct indices have the same key under every permutation.
    a, b, c = np.sort(samples, axis=1).T
    return (a * pool_size + b) * pool_size + c


def _distortion(distances, samples):
    source, target = distances
    a, b, c = samples.T
    # Use long, rigidly consistent edges to give the three-point fit leverage.
    source_edges = np.column_stack((source[a, b], source[a, c], source[b, c]))
    target_edges = np.column_stack((target[a, b], target[a, c], target[b, c]))
    return np.square(source_edges - target_edges).sum(axis=1) / np.maximum(source_edges.min(axis=1) ** 2, 0.01)


class _CertificateStream:
    def __init__(self, conflicts, draws, *, unique, distances=None):
        self.size = len(conflicts)
        self.conflicts = conflicts
        self.distances = distances
        self.draws = draws[8192:]
        self.draw_offset = 0
        samples, distinct = _sample_pool(draws[:8192], self.size)
        self.samples = samples[_compatible(samples, distinct, conflicts)]
        if distances is not None and len(self.samples):
            # Pair a well-conditioned proposal with one from the original order.
            quality = np.argsort(_distortion(distances, self.samples), kind="stable")
            ordered = np.column_stack((quality, np.arange(len(quality)))).ravel()
            self.samples = self.samples[ordered]
        self.offset = 0
        self.seen = set()
        self.unique = unique
        self.keys = _triplet_keys(self.samples, self.size) if unique else None
        self.guided = np.empty((0, 3), dtype=int)
        self.guided_keys = np.empty(0, dtype=int)

    def explore(self, count):
        if not self.unique:
            selected = self.samples[self.offset:self.offset + count]
            self.offset += len(selected)
            return selected
        accepted = []
        while self.offset < len(self.samples) and len(accepted) < count:
            key = int(self.keys[self.offset])
            if key not in self.seen:
                accepted.append(self.offset)
                self.seen.add(key)
            self.offset += 1
        return self.samples[accepted]

    def _random_guided(self, anchors):
        draws = self.draws[self.draw_offset:self.draw_offset + 128]
        self.draw_offset += len(draws)
        proposed = _draw_index(draws, self.size)
        proposed[:, 0] = anchors[_draw_index(draws[:, 0], len(anchors))]
        return proposed, draws

    def _conditioned_guided(self, anchors, count):
        draws = self.draws[self.draw_offset:self.draw_offset + 4 * max(count, 8)]
        self.draw_offset += len(draws)
        draws = draws[:len(draws) // 2 * 2]
        first, second = draws[::2], draws[1::2]
        a, b = anchors[_draw_index(first[:, :2], len(anchors))].T
        valid = (a != b) & ~self.conflicts[a, b]
        a, b, first, second = a[valid], b[valid], first[valid], second[valid]
        adjacent = ~(self.conflicts[a] | self.conflicts[b])
        rows = np.arange(len(a))
        adjacent[rows, a] = adjacent[rows, b] = False
        cumulative = np.cumsum(adjacent, axis=1, dtype=np.int32)
        degree = cumulative[:, -1]
        valid = degree > 0
        a, b, cumulative, degree = a[valid], b[valid], cumulative[valid], degree[valid]
        ranks = _draw_index(np.column_stack((first[valid, 2], second[valid, 2])), degree[:, None])
        c = np.argmax(cumulative[:, None, :] > ranks[:, :, None], axis=2)
        proposal_a = np.column_stack((a, b, c[:, 0]))
        proposal_b = np.column_stack((a, b, c[:, 1]))
        return np.where((_distortion(self.distances, proposal_a) <= _distortion(self.distances, proposal_b))[:, None],
                        proposal_a, proposal_b)

    def guide(self, count, anchors, *, mixed, prior=None):
        if len(anchors) < 3:
            return self.samples[:0]
        if len(self.guided) < count and self.draw_offset < len(self.draws):
            if self.distances is not None:
                compatible = self._conditioned_guided(anchors, count)
            else:
                proposed, draws = self._random_guided(anchors)
                if prior is not None:
                    proposed[::3, 0] = prior[_draw_index(draws[::3, 0], len(prior))]
                if mixed:
                    proposed[1::2, 1] = anchors[_draw_index(draws[1::2, 1], len(anchors))]
                a, b, c = proposed.T
                distinct = (a != b) & (a != c) & (b != c)
                compatible = proposed[_compatible(proposed, distinct, self.conflicts)]
            self.guided = np.concatenate((self.guided, compatible))
            self.guided_keys = np.concatenate((self.guided_keys, _triplet_keys(compatible, self.size)))
        accepted = []
        offset = 0
        while offset < len(self.guided) and len(accepted) < count:
            key = int(self.guided_keys[offset])
            if key not in self.seen:
                accepted.append(offset)
                self.seen.add(key)
            offset += 1
        selected = self.guided[accepted]
        self.guided = self.guided[offset:]
        self.guided_keys = self.guided_keys[offset:]
        return selected

    def reset_guidance(self):
        # Remaining proposals were conditioned on the previous incumbent.
        self.guided = self.guided[:0]
        self.guided_keys = self.guided_keys[:0]


class _ReorderedStream:
    """Use pose evidence to prioritize already certified, untried seeds."""

    def __init__(self, conflicts, draws, *, alternate):
        stream = _CertificateStream(conflicts, draws, unique=False)
        _, first = np.unique(_triplet_keys(stream.samples, stream.size), return_index=True)
        self.samples = stream.samples[np.sort(first)]
        self.live = np.ones(len(self.samples), dtype=bool)
        self.priority = np.empty(0, dtype=int)
        self.conflicts = conflicts
        self.alternate = alternate

    def update(self, anchors):
        if len(anchors) < 4:
            self.priority = self.priority[:0]
            return
        if self.alternate:
            # These vertices cannot be inliers with a majority of the current anchors.
            contrasting = 2 * self.conflicts[:, anchors].sum(axis=1) > len(anchors)
            self.priority = np.flatnonzero(contrasting[self.samples].any(axis=1))
        else:
            supported = np.zeros(len(self.conflicts), dtype=bool)
            supported[anchors] = True
            shared = supported[self.samples].sum(axis=1)
            self.priority = np.concatenate((np.flatnonzero(shared >= 2), np.flatnonzero(shared == 1)))

    def take(self, count, *, use_feedback):
        picks = self.priority[self.live[self.priority]][:count // 3] if use_feedback else self.priority[:0]
        self.live[picks] = False
        ordinary = np.flatnonzero(self.live)[:count - len(picks)]
        self.live[ordinary] = False
        return self.samples[np.concatenate((ordinary, picks))], len(picks)


class _Expansion:
    """Use verified mutual anchors to try matches outside the initial pool."""

    def __init__(self, source, target, pool, draws, epsilon):
        self.source = source
        self.target = target
        self.pool = pool
        self.draws = draws[8192:]
        self.offset = 0
        self.epsilon = epsilon
        self.outside = np.ones(len(source), dtype=bool)
        self.outside[pool] = False
        self.anchors = pool[:0]
        self.near = pool[:0]
        self.used = set()

    def update(self, winner):
        self.anchors = self.pool[winner.mask[self.pool]]
        residuals = winner.pose.residuals(self.source, self.target)
        self.near = np.flatnonzero(self.outside & (residuals <= 1.5 * self.epsilon))

    def guide(self, count):
        if len(self.anchors) < 3 or not len(self.near) or not count:
            return np.empty((0, 3), dtype=int)
        draws = self.draws[self.offset:self.offset + 4 * count]
        self.offset += len(draws)
        a, b = self.anchors[_draw_index(draws[:, :2], len(self.anchors))].T
        c = self.near[_draw_index(draws[:, 2], len(self.near))]
        distinct = a != b
        proposed = np.column_stack((a[distinct], b[distinct], c[distinct]))
        points = self.source[proposed]
        targets = self.target[proposed]
        order = [1, 2, 0]
        dp = np.linalg.norm(points - points[:, order], axis=2)
        dq = np.linalg.norm(targets - targets[:, order], axis=2)
        compatible = proposed[~_distance_violations(dp, dq, self.epsilon).any(axis=1)]
        fresh = []
        for index, key in enumerate(_triplet_keys(compatible, len(self.source))):
            key = int(key)
            if key not in self.used:
                self.used.add(key)
                fresh.append(index)
                if len(fresh) == count:
                    break
        return compatible[fresh]


def _certified_neighborhood(source, target, epsilon, pool, winner):
    anchors = pool[winner.mask[pool]]
    if len(anchors) < 3:
        return anchors[:0]
    eligible = winner.pose.residuals(source, target) <= 1.5 * epsilon
    eligible[pool] = False
    neighbors = np.flatnonzero(eligible)
    if not len(neighbors):
        return neighbors
    dp = np.linalg.norm(source[anchors, None] - source[neighbors], axis=2)
    dq = np.linalg.norm(target[anchors, None] - target[neighbors], axis=2)
    accepted = neighbors[~_distance_violations(dp, dq, epsilon).any(axis=0)]
    if not len(accepted):
        return accepted
    return np.concatenate((anchors, accepted))


@dataclass(frozen=True)
class AdaptiveResult:
    fit: RansacResult
    guided_fits: int
    local_fits: int


def adaptive_ransac(source, target, epsilon, pool, draws, *, sampler, budget_ms=2.90, reserve_ms=0.45,
                    confidence=None):
    """Search in small batches and reserve time for refinement before the deadline."""
    if sampler not in METHODS:
        raise ValueError(f"Unknown adaptive sampler: {sampler}")
    if not np.isfinite(budget_ms) or not 0 < reserve_ms < budget_ms:
        raise ValueError("Require a positive reserve smaller than the finite budget")
    start = perf_counter()
    source, target, pool = _solver_inputs(source, target, epsilon, pool)
    draws = np.asarray(draws, dtype=np.float64)
    if sampler in ("confidence_filter", "confidence_adaptive"):
        if confidence is None:
            raise ValueError("The confidence sampler requires descriptor confidence values")
        confidence = np.asarray(confidence, dtype=np.float64)
        if confidence.shape != (len(source),) or not np.isfinite(confidence).all():
            raise ValueError("Confidence must contain one finite value per source point")
    deadline = start + budget_ms / 1000
    cutoff = deadline - reserve_ms / 1000
    refit = sampler == "certificate_refit"
    adaptive = sampler in ADAPTIVE_METHODS and not refit
    reorder = sampler in ("reorder_support", "reorder_alternate")
    expand = sampler in ("expand_pool", "expand_pool_local")
    conditioned = sampler in ("conditioned_triangles", "conditioned_mutual")
    use_mutual_guide = sampler in ("mutual_anchors", "mutual_local", "conditioned_mutual", "adaptive_weighted",
                                   "confidence_adaptive")
    mutual_bonus = 2 if sampler in ("weighted_filter", "adaptive_weighted") else 0
    guide_pool = pool if use_mutual_guide or mutual_bonus else None
    if expand:
        expansion = _Expansion(source, target, pool, draws, epsilon)
    if sampler == "mutual":
        samples, distinct = _sample_pool(draws[:2048], len(pool))
        ordinary = samples[distinct]
    else:
        distances = _residual_distances(source[pool], target[pool], epsilon) if conditioned else None
        conflicts = (_distance_conflicts(*distances, epsilon) if conditioned
                     else _residual_conflicts(source[pool], target[pool], epsilon))
        if reorder:
            ordered = _ReorderedStream(conflicts, draws, alternate=sampler == "reorder_alternate")
        else:
            stream = _CertificateStream(conflicts, draws, unique=sampler not in ("fast_filter", "certificate_refit"),
                                        distances=distances)
    winner = None
    anchors = np.empty(0, dtype=int)
    prior = None
    if sampler in ("confidence_filter", "confidence_adaptive"):
        ranked = np.argsort(-confidence[pool], kind="stable")
        prior = ranked[:max(3, len(ranked) // 3)]
    guide_rank = (0, 0, 0.0)
    fitted = scored = guided_fits = local_fits = 0
    offset = 0
    seconds_per_fit = 0.000017
    while True:
        begin = perf_counter()
        affordable = int((cutoff - begin) / seconds_per_fit)
        batch_size = min(16 if not fitted else 32, affordable)
        if batch_size <= 0:
            break
        if sampler == "mutual":
            selected = pool[ordinary[offset:offset + batch_size]]
            offset += len(selected)
            guided_count = 0
        elif reorder:
            selected, guided_count = ordered.take(batch_size, use_feedback=scored >= 32)
            selected = pool[selected]
        elif expand:
            guided = expansion.guide(batch_size // 3) if scored >= 32 else np.empty((0, 3), dtype=int)
            selected = np.concatenate((pool[stream.explore(batch_size - len(guided))], guided))
            guided_count = len(guided)
        else:
            minimum_anchors = 4 if use_mutual_guide else 3
            fraction = 4 if use_mutual_guide and len(anchors) < 8 else 2
            if prior is not None:
                trusted = adaptive and scored >= 32 and len(anchors) >= minimum_anchors
                guided = stream.guide(batch_size // 2, anchors if trusted else prior, mixed=False, prior=prior)
            elif adaptive and scored >= 32 and len(anchors) >= minimum_anchors:
                guided = stream.guide(batch_size // fraction, anchors, mixed=sampler != "one_anchor")
            else:
                guided = stream.samples[:0]
            selected = pool[np.concatenate((stream.explore(batch_size - len(guided)), guided))]
            guided_count = len(guided)
        if not len(selected):
            break
        fit_begin = perf_counter()
        feasible = min(len(selected), int((cutoff - fit_begin) / seconds_per_fit))
        if feasible <= 0:
            break
        guided_count = max(0, feasible - (len(selected) - guided_count))
        selected = selected[:feasible]
        current, count, guide = _hypothesis_batch(source, target, epsilon, selected, guide_pool, mutual_bonus)
        end = perf_counter()
        fitted += len(selected)
        guided_fits += guided_count
        if end > cutoff:
            break
        scored += count
        if current is not None and (winner is None or current.rank > winner.rank):
            winner = current
            if expand:
                expansion.update(winner)
                if (sampler == "expand_pool_local" and len(expansion.anchors) >= 3 and len(expansion.near)
                        and cutoff - perf_counter() > 0.00020):
                    seed = np.concatenate((expansion.anchors, expansion.near))
                    rotation, translation, singular = fit_rigid(source[seed], target[seed])
                    local_fits += 1
                    if singular[1] > 1e-12:
                        local_pose = _score_pose(source, target, epsilon, Pose(rotation, translation))
                        if perf_counter() < cutoff and local_pose.rank > winner.rank:
                            winner = local_pose
                            expansion.update(winner)
            elif adaptive and not use_mutual_guide:
                guide = winner
        if guide is not None and adaptive:
            updated = np.flatnonzero(guide.mask[pool])
            rank = (len(updated), *guide.rank)
            if not use_mutual_guide or rank > guide_rank:
                guide_rank = rank
                if not np.array_equal(anchors, updated):
                    anchors = updated
                    if reorder:
                        ordered.update(anchors)
                    else:
                        stream.reset_guidance()
                    if sampler == "mutual_local" and len(anchors) >= 4 and cutoff - perf_counter() > 0.00020:
                        seed = pool[anchors]
                        rotation, translation, singular = fit_rigid(source[seed], target[seed])
                        local_fits += 1
                        if singular[1] > 1e-12:
                            local_pose = _score_pose(source, target, epsilon, Pose(rotation, translation))
                            if perf_counter() < cutoff and local_pose.rank > winner.rank:
                                winner = local_pose
        # Drop the estimate slowly and respond immediately to a slower batch.
        observed = (end - fit_begin) / len(selected)
        seconds_per_fit = max(1.15 * observed, 0.8 * seconds_per_fit)

    if refit and winner is not None and deadline - perf_counter() > 0.00032:
        indices = _certified_neighborhood(source, target, epsilon, pool, winner)
        if len(indices) and deadline - perf_counter() > 0.00017:
            rotation, translation, singular = fit_rigid(source[indices], target[indices])
            local_fits += 1
            if singular[1] > 1e-12:
                local = _score_pose(source, target, epsilon, Pose(rotation, translation))
                if perf_counter() < deadline and local.rank > winner.rank:
                    winner = local
    fit = _refine_consensus(source, target, epsilon, winner, fitted, scored, guide_pool, mutual_bonus)
    return AdaptiveResult(fit, guided_fits, local_fits)
