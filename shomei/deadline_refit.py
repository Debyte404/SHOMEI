"""Bounded batches and a single set of adaptive local fits for verification."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .certificate import _distance_violations, _residual_conflicts
from .native_batch import FinalistEvidence, NativeBatch, OverlapGrid
from .registration import (RansacResult, _Consensus, _fit_weighted_rigid, _hypothesis_batch, _rank_poses,
                           _sample_pool, _solver_inputs)


DRAW_METHODS = ("native_stream", "native_unique", "native_checkpoint")
REVERSE_METHODS = {"native_reverse_rank": 1.25, "native_reverse_strong": 2.50}
EXPANDED_SHORTLISTS = {
    "native_shortlist8": (8, 0, 0.00033),
    "native_shortlist12": (12, 0, 0.00038),
    "native_shortlist_split": (4, 4, 0.00033),
    "native_shortlist_refit": (4, 4, 0.00034),
    "native_shortlist_refit_fast": (4, 4, 0.00026),
    "native_shortlist_refit_large": (6, 6, 0.00036),
    "native_shortlist_refit_three": (3, 0, 0.00036),
    "native_shortlist_refit_forward": (12, 0, 0.00036),
    "native_shortlist_refit_unscreened": (12, 0, 0.00036),
    "native_shortlist_refit_pair": (4, 4, 0.00036),
}
REASSIGN_METHODS = ("native_shortlist_refit", "native_shortlist_refit_fast",
                    "native_shortlist_refit_large", "native_shortlist_refit_three",
                    "native_shortlist_refit_forward", "native_shortlist_refit_unscreened",
                    "native_shortlist_refit_pair")
ALTERNATE_METHODS = {"native_alternate2": 2, "native_alternate4": 4, **dict.fromkeys(EXPANDED_SHORTLISTS, 4)}
FINALIST_WEIGHTS = {**REVERSE_METHODS, **dict.fromkeys(ALTERNATE_METHODS, 0.75)}
ON_DEMAND_METHODS = {"native_stream_dense": 512, "native_stream_768": 768, "native_stream_1024": 1024,
                     "native_stream_1536": 1536, **dict.fromkeys(FINALIST_WEIGHTS, 768)}
WIDE_METHODS = {"native_support_rank": 384, "native_dense_rank": 512, "native_dense_768": 768,
                "native_dense_1024": 1024, **ON_DEMAND_METHODS}
RANK_METHODS = {"native_soft_rank": 1, "native_msac_rank": 2, "native_target_rank": 3, "native_spread_rank": 3,
                **dict.fromkeys(WIDE_METHODS, 1)}
OVERLAP_METHODS = {"native_overlap_rank": 0.75, "native_overlap_strong": 1.50}
BOUNDED_METHODS = ("bounded_refit", "bounded_robust", "native_refit", "native_robust", "native_fused",
                   *DRAW_METHODS, *RANK_METHODS, *OVERLAP_METHODS)


@dataclass(frozen=True)
class BoundedResult:
    fit: RansacResult
    local_fits: int
    setup_ms: float
    search_ms: float
    refit_ms: float
    largest_batch_ms: float


@dataclass(frozen=True)
class _Search:
    winner: _Consensus | None
    parameters: np.ndarray | None
    fitted: int
    scored: int
    largest_batch: float
    checkpoint: np.ndarray | None = None


def _search_draws(scorer, draws, search_stop, work_stop, *, checkpoint_after=None):
    winner_parameters = None
    checkpoint = None
    best_rank = (-1, 0.0)
    offset = fitted = scored = 0
    largest_batch = 0.0
    rate = 0.000005
    while offset < len(draws):
        before = perf_counter()
        remaining = search_stop - before
        affordable = int((remaining - 0.000035) / rate)
        fit_limit = min(16 if not fitted else 32, affordable)
        if fit_limit <= 0:
            break
        stop = min(offset + 2048, len(draws))
        consumed, attempted, valid = scorer.evaluate_draws(draws[offset:stop], fit_limit)
        after = perf_counter()
        duration = after - before
        largest_batch = max(largest_batch, duration)
        offset += consumed
        fitted += attempted
        if after > work_stop or not consumed:
            break
        scored += valid
        if attempted:
            rate = max(1.18 * duration / attempted, 0.8 * rate)
        if valid:
            rank = scorer.rank
            if rank > best_rank:
                best_rank = rank
                winner_parameters = scorer.parameters()
        if checkpoint_after is not None and checkpoint is None and scored >= checkpoint_after:
            checkpoint = winner_parameters
    return _Search(None, winner_parameters, fitted, scored, largest_batch, checkpoint)


def _proposal_block(pool, conflicts, draws):
    samples, distinct = _sample_pool(draws, len(pool))
    a, b, c = samples.T
    compatible = distinct & ~(conflicts[a, b] | conflicts[a, c] | conflicts[b, c])
    return pool[samples[compatible]]


def _local_weights(source, target, epsilon, pool, winner, *, robust):
    """Select at most 24 anchors and 64 outside matches for certificate checks."""
    base = winner.mask.astype(np.float64)
    anchors = pool[winner.mask[pool]][:24]
    if len(anchors) < 3:
        return base[None, :]
    delta = winner.pose.apply(source) - target
    squared = np.einsum("ni,ni->n", delta, delta)
    limit = (1.5 * epsilon) ** 2
    nearby = squared <= limit
    nearby[pool] = False
    neighbors = np.flatnonzero(nearby)
    if len(neighbors) > 64:
        neighbors = neighbors[np.argsort(squared[neighbors], kind="stable")[:64]]
    if not len(neighbors):
        return base[None, :]
    dp = source[anchors, None] - source[neighbors]
    dq = target[anchors, None] - target[neighbors]
    violations = _distance_violations(
        np.sqrt(np.einsum("...i,...i->...", dp, dp)),
        np.sqrt(np.einsum("...i,...i->...", dq, dq)),
        epsilon,
    )
    accepted = neighbors[~violations.any(axis=0)]
    if not len(accepted):
        return base[None, :]
    expanded = np.zeros_like(base)
    expanded[anchors] = expanded[accepted] = 1.0
    if not robust or limit == 0:
        return np.stack((base, expanded))
    robust_weights = expanded * np.square(np.maximum(0.05, 1 - squared / limit))
    return np.stack((base, expanded, robust_weights))


def _search_triplets(source, target, epsilon, pool, conflicts, draws, search_stop, work_stop, scorer, fused):
    winner = None
    winner_parameters = None
    best_rank = (-1, 0.0)
    fitted = scored = 0
    largest_batch = 0.0
    rate = 0.000005 if scorer is not None else 0.000016
    block_size = 2048
    draw_limit = min(len(draws), 32768 if scorer is not None else 16384)
    for offset in range(0, draw_limit, block_size):
        if search_stop - perf_counter() < 0.00011:
            break
        block = _proposal_block(pool, conflicts, draws[offset : min(offset + block_size, draw_limit)])
        if fused:
            block = np.asarray(block, dtype=np.int32)
        position = 0
        while position < len(block):
            before = perf_counter()
            affordable = int((search_stop - before - 0.000035) / rate)
            count = min(16 if not fitted else 32, affordable, len(block) - position)
            if count <= 0:
                break
            seeds = block[position : position + count]
            if scorer is None:
                candidate, valid, _ = _hypothesis_batch(source, target, epsilon, seeds)
            elif not fused:
                candidate, valid, _ = scorer.score(seeds)
            else:
                candidate = None
                valid = scorer.evaluate(seeds)
            after = perf_counter()
            duration = after - before
            largest_batch = max(largest_batch, duration)
            rate = max(1.18 * duration / count, 0.8 * rate)
            fitted += count
            position += count
            if after > work_stop:
                break
            scored += valid
            if fused and valid and scorer.rank > best_rank:
                best_rank = scorer.rank
                winner_parameters = scorer.parameters()
            elif candidate is not None and (winner is None or candidate.rank > winner.rank):
                winner = candidate
        if position < len(block):
            break
    return _Search(winner, winner_parameters, fitted, scored, largest_batch)


def _combined_rank(candidate, evidence, weight):
    pose = np.concatenate((candidate.pose.rotation.ravel(), candidate.pose.translation))
    return candidate.rank[0] + weight * evidence.score(pose), candidate.rank[1]


def bounded_ransac(source, target, epsilon, pool, draws, *, sampler, budget_ms=2.90, tail_margin_ms=0.60,
                   native_kernel=None, target_ids=None, validation=None, target_cloud=None, match_evidence=None):
    """Keep the best completed pose and finish native work ahead of the deadline."""
    if sampler not in ("bounded_filter", "native_filter", *BOUNDED_METHODS):
        raise ValueError(f"Unknown bounded sampler: {sampler}")
    if not np.isfinite(budget_ms) or not 0 < tail_margin_ms < budget_ms:
        raise ValueError("Require a positive tail margin smaller than the finite budget")
    native = sampler.startswith("native_")
    on_demand = sampler in ON_DEMAND_METHODS
    streamed = on_demand or sampler in DRAW_METHODS
    overlap_weight = OVERLAP_METHODS.get(sampler, 0)
    evidence_weight = FINALIST_WEIGHTS.get(sampler, 0)
    shortlist_size, alternate_slots, finalist_reserve = EXPANDED_SHORTLISTS.get(sampler, (3, 0, 0.00028))
    rank_mode = RANK_METHODS.get(sampler, 1 if overlap_weight else 0)
    preserve_checkpoint = sampler == "native_checkpoint"
    if native and native_kernel is None:
        raise ValueError("Native refitting requires the local batch library")
    if overlap_weight and (validation is None or target_cloud is None or epsilon <= 0):
        raise ValueError("Overlap ranking requires validation points, a target cloud, and a positive tolerance")
    if evidence_weight and (match_evidence is None or epsilon <= 0):
        raise ValueError("Finalist ranking requires extra matches and a positive tolerance")
    start = perf_counter()
    work_stop = start + (budget_ms - tail_margin_ms) / 1000
    refit = sampler not in ("bounded_filter", "native_filter")
    refit_reserve = 0.00034 if preserve_checkpoint else 0.00025 if refit else 0.00012
    if overlap_weight:
        refit_reserve = 0.00046
    elif evidence_weight:
        refit_reserve = finalist_reserve
    search_stop = work_stop - refit_reserve
    # NativeBatch and prepare_draws validate the full arrays and pool for streamed fits.
    if not on_demand:
        source, target, pool = _solver_inputs(source, target, epsilon, pool)
    conflicts = None if on_demand else _residual_conflicts(source[pool], target[pool], epsilon)
    scorer = NativeBatch(native_kernel, source, target, epsilon) if native else None
    if on_demand:
        source, target = scorer.source, scorer.target
        pool = np.asarray(pool)
    if overlap_weight:
        scorer.prepare_shortlist()
    elif evidence_weight:
        if sampler in ALTERNATE_METHODS:
            if match_evidence[1] is None or len(match_evidence[0]) != len(source):
                raise ValueError("Alternate scoring requires one evidence row per forward match")
        scorer.prepare_shortlist(capacity=shortlist_size, alternates=match_evidence[2],
                                 alternate_capacity=alternate_slots)
    elif rank_mode:
        groups = None
        if sampler == "native_target_rank":
            if target_ids is None or np.asarray(target_ids).shape != (len(source),):
                raise ValueError("Target ranking requires one target ID per match")
            _, groups = np.unique(target_ids, return_inverse=True)
        elif sampler == "native_spread_rank":
            cells = np.floor(source / (4 * epsilon)) if epsilon else source
            _, groups = np.unique(cells, axis=0, return_inverse=True)
        scorer.prepare_ranking(rank_mode, groups)
    if streamed:
        if sampler == "native_shortlist_refit_unscreened":
            # Matched control. Keep the stream, native fit, scorer, and refit
            # unchanged and accept every distinct-index triple.
            conflicts = np.zeros((len(pool), len(pool)), dtype=np.uint8)
        scorer.prepare_draws(pool, conflicts, unique=sampler == "native_unique")
        if on_demand:
            pool = pool.astype(int, copy=False)
    setup_end = perf_counter()
    if streamed:
        search = _search_draws(scorer, draws[:32768 if on_demand else 65536], search_stop, work_stop,
                               checkpoint_after=512 if preserve_checkpoint else None)
    else:
        search = _search_triplets(source, target, epsilon, pool, conflicts, draws, search_stop, work_stop,
                                  scorer, sampler == "native_fused" or bool(rank_mode))

    refit_start = perf_counter()
    winner = search.winner if search.parameters is None else scorer.estimate(search.parameters)
    overlap_grid = None
    evidence = None
    winner_bonus = None
    runner_up = None
    if overlap_weight and winner is not None and work_stop - perf_counter() >= 0.00025:
        finalists = scorer.finalists()
        if len(finalists) > 1 and len(validation):
            grid = OverlapGrid(native_kernel, validation, target_cloud, 1.5 * epsilon)
            votes = [overlap_weight * grid.hits(pose) for pose in finalists]
            best = max(range(len(finalists)), key=lambda i: (finalists[i, 14] + votes[i], -finalists[i, 13]))
            if perf_counter() <= work_stop:
                winner = scorer.estimate(finalists[best])
                winner_bonus = votes[best]
                overlap_grid = grid
    if evidence_weight and winner is not None and len(match_evidence[0]) and work_stop - perf_counter() >= 0.00010:
        finalists = scorer.finalists()
        if len(finalists) > 1:
            verifier = FinalistEvidence(native_kernel, *match_evidence, epsilon)
            bonuses = [evidence_weight * verifier.score(item) for item in finalists]
            best = max(range(len(finalists)), key=lambda i: (finalists[i, 14] + bonuses[i], -finalists[i, 13]))
            if perf_counter() <= work_stop:
                winner = scorer.estimate(finalists[best])
                winner_bonus = bonuses[best]
                evidence = verifier
                if sampler == "native_shortlist_refit_pair":
                    offsets = finalists[:, :12] - finalists[best, :12]
                    translation_squared = np.einsum("ij,ij->i", offsets[:, 9:], offsets[:, 9:])
                    rotation_squared = np.einsum("ij,ij->i", offsets[:, :9], offsets[:, :9])
                    distinct = (translation_squared >= 0.04) | (rotation_squared >= 0.10)
                    if distinct.any():
                        second = max(np.flatnonzero(distinct),
                                     key=lambda i: (finalists[i, 14] + bonuses[i], -finalists[i, 13]))
                        runner_up = finalists[second]
    local_fits = 0
    if winner is not None and winner.support >= 3:
        weights = None
        refit_target = target
        if sampler in REASSIGN_METHODS and evidence is not None and work_stop - perf_counter() >= 0.00012:
            pose = np.concatenate((winner.pose.rotation.ravel(), winner.pose.translation))
            assigned, soft_weights = evidence.reassign(pose)
            if soft_weights is not None:
                refit_target, weights = assigned, soft_weights[None, :]
        if weights is None and refit and work_stop - refit_start >= 0.00017:
            weights = _local_weights(source, target, epsilon, pool, winner,
                                     robust=sampler != "bounded_refit" and sampler != "native_refit")
        if weights is None:
            weights = winner.mask[None, :].astype(np.float64)
        if (search.checkpoint is not None and not np.array_equal(search.checkpoint, search.parameters)
                and work_stop - perf_counter() >= 0.00024):
            earlier = scorer.estimate(search.checkpoint)
            if earlier.support >= 3 and not np.array_equal(earlier.mask, winner.mask):
                alternative = _local_weights(source, target, epsilon, pool, earlier, robust=True)
                weights = np.vstack((weights, alternative))
                if earlier.rank > winner.rank:
                    winner = earlier
        if work_stop - perf_counter() >= 0.00009:
            rotation, translation, singular = _fit_weighted_rigid(source, refit_target, weights)
            valid = singular[:, 1] > 1e-12
            local_fits = len(weights)
            if rank_mode:
                candidate = scorer.rank_refits(rotation[valid], translation[valid])
            else:
                candidate, _, _ = _rank_poses(source, target, epsilon, rotation[valid], translation[valid])
            if candidate is not None:
                candidate_rank, winner_rank = candidate.rank, winner.rank
                if winner_bonus is not None:
                    if overlap_grid is not None:
                        pose = np.concatenate((candidate.pose.rotation.ravel(), candidate.pose.translation))
                        bonus = overlap_weight * overlap_grid.hits(pose)
                        candidate_rank = (candidate_rank[0] + bonus, candidate_rank[1])
                    else:
                        candidate_rank = _combined_rank(candidate, evidence, evidence_weight)
                    winner_rank = (winner_rank[0] + winner_bonus, winner_rank[1])
                if perf_counter() <= work_stop and candidate_rank >= winner_rank:
                    winner = candidate
    if runner_up is not None and work_stop - perf_counter() >= 0.000105:
        assigned, weights = evidence.reassign(runner_up)
        if weights is not None and work_stop - perf_counter() >= 0.000065:
            rotation, translation, singular = _fit_weighted_rigid(source, assigned, weights[None, :])
            valid = singular[:, 1] > 1e-12
            local_fits += 1
            candidate = scorer.rank_refits(rotation[valid], translation[valid])
            if candidate is not None:
                improves = _combined_rank(candidate, evidence, evidence_weight) > _combined_rank(
                    winner, evidence, evidence_weight,
                )
                if improves and perf_counter() <= work_stop:
                    winner = candidate
    finish = perf_counter()
    result = RansacResult(None if winner is None else winner.pose,
                          np.zeros(len(source), dtype=bool) if winner is None else winner.mask,
                          search.fitted, search.scored)
    return BoundedResult(result, local_fits, 1000 * (setup_end - start), 1000 * (refit_start - setup_end),
                         1000 * (finish - refit_start), 1000 * search.largest_batch)
