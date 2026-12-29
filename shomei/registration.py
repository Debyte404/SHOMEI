"""Rigid alignment and a seeded three-point RANSAC baseline."""
from dataclasses import dataclass
import numpy as np

from .certificate import _pack_residual_conflicts, _residual_conflicts


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points):
        return points @ self.rotation.T + self.translation

    def residuals(self, source, target):
        return np.linalg.norm(self.apply(source) - target, axis=-1)


def fit_rigid(source, target):
    """Fit proper rotations to one N x 3 pair or a batch of pairs."""
    source_mean = source.mean(axis=-2)
    target_mean = target.mean(axis=-2)
    x = source - source_mean[..., None, :]
    y = target - target_mean[..., None, :]
    covariance = np.swapaxes(y, -1, -2) @ x
    return _fit_covariance(covariance, source_mean, target_mean)


def _fit_covariance(covariance, source_mean, target_mean):
    u, singular, vh = np.linalg.svd(covariance)
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    rotation = u @ vh
    translation = target_mean - (rotation @ source_mean[..., None])[..., 0]
    return rotation, translation, singular


def _fit_weighted_rigid(source, target, weights):
    """Fit one proper pose per row of positive-total correspondence weights."""
    normalizer = weights.sum(axis=1, keepdims=True)
    source_mean = (weights @ source) / normalizer
    target_mean = (weights @ target) / normalizer
    x = (source - source_mean[:, None, :]) * weights[:, :, None]
    y = target - target_mean[:, None, :]
    return _fit_covariance(np.swapaxes(y, -1, -2) @ x, source_mean, target_mean)


def pose_errors(estimate, reference):
    cosine = (np.trace(estimate.rotation @ reference.rotation.T) - 1) / 2
    return (
        float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        float(np.linalg.norm(estimate.translation - reference.translation)),
    )


def spectral_pool(source, target, epsilon):
    """Rank by soft pairwise compatibility and retain the top quarter."""
    source_distances = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=-1)
    target_distances = np.linalg.norm(target[:, None, :] - target[None, :, :], axis=-1)
    disagreement = (source_distances - target_distances) / (2 * epsilon)
    affinity = np.maximum(0, 1 - np.square(disagreement))
    np.fill_diagonal(affinity, 0)
    weights = np.ones(len(source))
    for _ in range(10):
        weights = affinity @ weights
        weights /= max(np.linalg.norm(weights), 1e-15)
    return np.argsort(-weights, kind="stable")[:max(3, len(weights) // 4)]


@dataclass(frozen=True)
class RansacResult:
    pose: Pose | None
    inliers: np.ndarray
    fitted_hypotheses: int
    scored_hypotheses: int
    pool_inlier_upper: int | None = None
    compatible_proposals: int | None = None


@dataclass(frozen=True)
class _Consensus:
    pose: Pose
    mask: np.ndarray
    support: int
    cost: float
    weighted_support: int | None = None
    selection_score: float | None = None

    @property
    def rank(self):
        if self.selection_score is not None:
            return self.selection_score, -self.cost
        support = self.support if self.weighted_support is None else self.weighted_support
        return support, -self.cost


def _rank_poses(source, target, epsilon, rotation, translation, guide_pool=None, mutual_bonus=0):
    if not len(rotation):
        return None, 0, None
    # One multiplication reuses the source across the entire hypothesis batch.
    residuals = (source @ rotation.reshape(-1, 3).T).reshape(len(source), len(rotation), 3)
    residuals += translation
    residuals -= target[:, None, :]
    squared = np.einsum("nhi,nhi->hn", residuals, residuals)
    cutoff = epsilon ** 2
    inliers = squared <= cutoff
    support = inliers.sum(axis=1)
    # Maximize the consensus count, then minimize the truncated sum of squares.
    np.minimum(squared, cutoff, out=squared)
    costs = squared.sum(axis=1)
    mutual_support = inliers[:, guide_pool].sum(axis=1) if guide_pool is not None else None
    weighted = support
    if mutual_bonus:
        weighted = support + mutual_bonus * mutual_support
        costs += mutual_bonus * squared[:, guide_pool].sum(axis=1)
    best = np.lexsort((costs, -weighted))[0]

    def estimate(index):
        return _Consensus(Pose(rotation[index], translation[index]), inliers[index],
                          int(support[index]), float(costs[index]), int(weighted[index]) if mutual_bonus else None)

    guide = None
    if guide_pool is not None:
        best_mutual = np.lexsort((costs, -support, -mutual_support))[0]
        guide = estimate(best_mutual)
    return estimate(best), len(rotation), guide


def _hypothesis_batch(source, target, epsilon, samples, guide_pool=None, mutual_bonus=0):
    rotation, translation, s = fit_rigid(source[samples], target[samples])
    valid = s[:, 1] > np.maximum(1e-12, s[:, 0] * 1e-6)
    return _rank_poses(source, target, epsilon, rotation[valid], translation[valid], guide_pool, mutual_bonus)


def _best_hypothesis(source, target, epsilon, samples):
    winner, count, _ = _hypothesis_batch(source, target, epsilon, samples)
    return winner, count


def _score_pose(source, target, epsilon, pose, guide_pool=None, mutual_bonus=0):
    residuals = pose.apply(source) - target
    squared = np.einsum("ni,ni->n", residuals, residuals)
    cutoff = epsilon ** 2
    mask = squared <= cutoff
    support = int(mask.sum())
    clipped = np.minimum(squared, cutoff)
    cost = float(clipped.sum())
    weighted = None
    if mutual_bonus:
        weighted = support + mutual_bonus * int(mask[guide_pool].sum())
        cost += mutual_bonus * float(clipped[guide_pool].sum())
    return _Consensus(pose, mask, support, cost, weighted)


def _refine_consensus(source, target, epsilon, winner, fitted, scored, guide_pool=None, mutual_bonus=0):
    if winner is None:
        return RansacResult(None, np.zeros(len(source), dtype=bool), fitted, scored)
    pose, mask = winner.pose, winner.mask
    if winner.support >= 3:
        if mutual_bonus:
            indices = np.concatenate((np.flatnonzero(mask), np.tile(guide_pool[mask[guide_pool]], mutual_bonus)))
            r, t, singular = fit_rigid(source[indices], target[indices])
        else:
            r, t, singular = fit_rigid(source[mask], target[mask])
        refined = Pose(r, t)
        if singular[1] > 1e-12:
            if mutual_bonus:
                candidate = _score_pose(source, target, epsilon, refined, guide_pool, mutual_bonus)
                if candidate.rank >= winner.rank:
                    pose, mask = refined, candidate.mask
            else:
                refined_mask = refined.residuals(source, target) <= epsilon
                if refined_mask.sum() >= winner.support:
                    pose, mask = refined, refined_mask
    return RansacResult(pose, mask, fitted, scored)


def _score_triplets(source, target, epsilon, samples):
    winner, scored = _best_hypothesis(source, target, epsilon, samples) if len(samples) else (None, 0)
    return _refine_consensus(source, target, epsilon, winner, len(samples), scored)


def _draw_index(draws, size):
    """Clamp finite draws to [0, 1], with 1.0 selecting the last item."""
    values = np.asarray(draws, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Draws must be finite")
    values = np.clip(values, 0.0, 1.0)
    sizes = np.asarray(size)
    return np.minimum((sizes * values).astype(np.int64), sizes.astype(np.int64) - 1)


def _validated_pool(pool, size):
    pool = np.asarray(pool)
    if pool.ndim != 1 or (pool.size and not np.issubdtype(pool.dtype, np.integer)):
        raise ValueError("Expected a one-dimensional integer pool")
    if np.any((pool < 0) | (pool >= size)):
        raise ValueError("Proposal index out of range")
    return pool.astype(int, copy=False)


def _solver_inputs(source, target, epsilon, pool):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or target.shape != source.shape:
        raise ValueError("Expected matching N x 3 source and target arrays")
    if not np.isfinite(epsilon) or epsilon < 0 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Coordinates and epsilon must be finite, with epsilon >= 0")
    return source, target, _validated_pool(pool, len(source))


def _sample_pool(triplets, size):
    triplets = np.asarray(triplets, dtype=np.float64)
    if triplets.ndim != 2 or triplets.shape[1] != 3:
        raise ValueError("triplets must be an N x 3 array")
    if size < 3:
        return np.empty((0, 3), dtype=int), np.empty(0, dtype=bool)
    samples = _draw_index(triplets, size)
    a, b, c = samples.T
    return samples, (a != b) & (a != c) & (b != c)


def ransac_result(source, target, epsilon, triplets, pool):
    """Fit from fixed independent draws into pool and score on the full mapping."""
    source, target, pool = _solver_inputs(source, target, epsilon, pool)
    samples, distinct = _sample_pool(triplets, len(pool))
    return _score_triplets(source, target, epsilon, pool[samples[distinct]])


def ransac(source, target, epsilon, triplets, pool):
    """Return a pose and full-set inlier mask, or no pose if all fits degenerate."""
    result = ransac_result(source, target, epsilon, triplets, pool)
    return result.pose, result.inliers


def certificate_ransac(source, target, epsilon, triplets, pool, *, fit_budget):
    """Fit only samples whose three matches may share one rigid pose.

    fit_budget counts ordinary draws before duplicate-index rejection. The
    solver budget counts draws in that prefix containing three different
    vertices. A longer proposal stream can change which seeds are used while
    keeping the same cap on three-point fits.
    """
    if not 0 < fit_budget <= len(triplets):
        raise ValueError("fit_budget must be positive and at most the number of draws")
    source, target, pool = _solver_inputs(source, target, epsilon, pool)
    conflicts = _residual_conflicts(source[pool], target[pool], epsilon)
    certificate = _pack_residual_conflicts(conflicts)
    samples, distinct = _sample_pool(triplets, len(pool))
    if certificate.inlier_upper < 3:
        return RansacResult(None, np.zeros(len(source), dtype=bool), 0, 0, certificate.inlier_upper, 0)
    a, b, c = samples.T
    compatible = distinct & ~(conflicts[a, b] | conflicts[a, c] | conflicts[b, c])
    budget = int(distinct[:fit_budget].sum())
    scored = _score_triplets(source, target, epsilon, pool[samples[compatible][:budget]])
    return RansacResult(scored.pose, scored.inliers, scored.fitted_hypotheses, scored.scored_hypotheses,
                        certificate.inlier_upper, int(compatible.sum()))
