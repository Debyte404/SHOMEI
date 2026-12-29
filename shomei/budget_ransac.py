"""Sample compatible triples directly and verify them within a time budget."""
from time import perf_counter

import numpy as np

from .certificate import _pack_residual_conflicts, _residual_conflicts
from .registration import _best_hypothesis, _draw_index, _refine_consensus, _sample_pool, _solver_inputs


def _compatible_triplets(conflicts, draws, *, prefer_supported):
    """Draw distinct compatible triangles in first-occurrence order.

    Weighting an edge by its number of common neighbors yields uniform triangle
    proposals before deduplication. The supported sampler uses squared edge
    weights on three of every four draws and uniform proposals for the rest.
    """
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != 3 or not np.isfinite(draws).all():
        raise ValueError("Expected finite N x 3 draws")
    draws = np.clip(draws, 0.0, 1.0)
    adjacency = ~conflicts
    np.fill_diagonal(adjacency, False)
    numeric = adjacency.astype(np.float32)
    common_counts = numeric @ numeric.T
    a, b = np.nonzero(np.triu(adjacency & (common_counts > 0), k=1))
    if not len(a):
        return np.empty((0, 3), dtype=int)

    weights = common_counts[a, b].astype(np.float64)
    cumulative = np.cumsum(weights)
    edges = np.searchsorted(cumulative, cumulative[-1] * draws[:, 0], side="right")
    if prefer_supported:
        cumulative_supported = np.cumsum(np.square(weights))
        supported = np.arange(len(draws)) % 4 != 0
        edges[supported] = np.searchsorted(cumulative_supported, cumulative_supported[-1] * draws[supported, 0],
                                           side="right")
    # A draw of exactly one selects the last valid edge or neighbor.
    edges = np.minimum(edges, len(a) - 1)
    a, b = a[edges], b[edges]
    common = adjacency[a] & adjacency[b]
    neighbor_rank = _draw_index(draws[:, 1], weights[edges])
    c = np.argmax(np.cumsum(common, axis=1, dtype=np.int32) > neighbor_rank[:, None], axis=1)

    triples = np.sort(np.column_stack((a, b, c)), axis=1)
    _, first = np.unique(triples, axis=0, return_index=True)
    return triples[np.sort(first)]


def _samples(source, target, epsilon, pool, draws, sampler):
    if sampler == "mutual":
        samples, distinct = _sample_pool(draws[:2048], len(pool))
        return pool[samples[distinct]]

    conflicts = _residual_conflicts(source[pool], target[pool], epsilon)
    if sampler in ("certificate_rejection", "certificate_fast_filter"):
        if sampler == "certificate_rejection" and _pack_residual_conflicts(conflicts).inlier_upper < 3:
            return np.empty((0, 3), dtype=int)
        samples, distinct = _sample_pool(draws[:8192], len(pool))
        a, b, c = samples.T
        allowed = distinct & ~(conflicts[a, b] | conflicts[a, c] | conflicts[b, c])
        return pool[samples[allowed]]

    proposals = _compatible_triplets(conflicts, draws[:1536], prefer_supported=sampler == "certificate_supported")
    return pool[proposals]


def _sample_batches(source, target, epsilon, pool, draws, sampler):
    if sampler != "certificate_refill":
        yield _samples(source, target, epsilon, pool, draws, sampler)
        return

    conflicts = _residual_conflicts(source[pool], target[pool], epsilon)
    seen = set()
    for start in range(0, len(draws), 2048):
        samples, distinct = _sample_pool(draws[start:start + 2048], len(pool))
        a, b, c = samples.T
        allowed = distinct & ~(conflicts[a, b] | conflicts[a, c] | conflicts[b, c])
        triplets = np.sort(samples[allowed], axis=1)
        fresh = []
        for triplet in triplets:
            key = tuple(triplet)
            if key not in seen:
                seen.add(key)
                fresh.append(triplet)
        if fresh:
            yield pool[np.asarray(fresh)]
        else:
            # Return control to the deadline checker even in a sparse graph.
            yield np.empty((0, 3), dtype=int)


def timed_ransac(source, target, epsilon, pool, draws, *, sampler, budget_ms):
    """Run a soft-budget search, using only batches finished before the cutoff.

    The clock includes the sampler. A small reserve covers final refinement.
    Late batches count toward runtime and fitted work even when their estimates
    are discarded. The caller can measure total verification latency.
    """
    if not np.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("budget_ms must be finite and positive")
    if sampler not in ("mutual", "certificate_rejection", "certificate_uniform", "certificate_supported",
                       "certificate_refill", "certificate_fast_filter"):
        raise ValueError(f"Unknown triplet sampler: {sampler}")
    start = perf_counter()
    source, target, pool = _solver_inputs(source, target, epsilon, pool)
    cutoff = start + budget_ms / 1000 - 0.0002
    batches = _sample_batches(source, target, epsilon, pool, draws, sampler)
    samples = next(batches, None)
    offset = 0
    winner = None
    fitted = scored = 0
    seconds_per_fit = 0.000010
    while samples is not None:
        begin = perf_counter()
        affordable = int((cutoff - begin) / seconds_per_fit)
        if affordable <= 0:
            break
        if offset == len(samples):
            samples = next(batches, None)
            offset = 0
            continue
        batch_size = min(len(samples) - offset, 64, affordable)
        current, count = _best_hypothesis(source, target, epsilon, samples[offset:offset + batch_size])
        end = perf_counter()
        fitted += batch_size
        offset += batch_size
        if end > cutoff:
            break
        scored += count
        if current is not None and (winner is None or current.rank > winner.rank):
            winner = current
        seconds_per_fit = 0.5 * (seconds_per_fit + (end - begin) / batch_size)
    return _refine_consensus(source, target, epsilon, winner, fitted, scored)
