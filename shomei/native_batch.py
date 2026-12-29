"""Optional local native kernel for three-point hypotheses."""
from ctypes import CDLL, Structure, byref, c_double, c_int, c_void_p
from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np

from .registration import Pose, _score_pose


def _points(values):
    points = np.ascontiguousarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N x 3 points")
    return points


def _alternatives(values, count):
    points = np.ascontiguousarray(values, dtype=np.float64)
    if (points.ndim != 3 or points.shape[0] != count or points.shape[1] < 1
            or points.shape[2] != 3 or not np.isfinite(points).all()):
        raise ValueError("Expected finite N x K x 3 alternative matches, K >= 1")
    return points


def _pose_buffer(values):
    pose = np.ascontiguousarray(values, dtype=np.float64)
    if pose.ndim != 1 or pose.size not in (12, 15) or not np.isfinite(pose).all():
        raise ValueError("Expected a 12-value pose or 15-value scored pose")
    return pose


def _triplet_indices(samples):
    ids = np.asarray(samples)
    if ids.ndim != 2 or ids.shape[1] != 3 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected an N x 3 integer index array")
    # The kernel skips out-of-bounds vertices. Never wrap one into a valid index.
    if ids.dtype != np.int32 and ids.size and (int(ids.min()) < -(2**31) or int(ids.max()) >= 2**31):
        raise ValueError("Triplet indices must fit in signed 32-bit integers")
    return np.ascontiguousarray(ids, dtype=np.int32)


class _AlternateShortlist(Structure):
    _fields_ = (("alternates", c_void_p), ("finalists", c_void_p), ("merits", c_void_p),
                ("choices", c_int), ("capacity", c_int))


def load_native_batch(library):
    handle = CDLL(Path(library).resolve())
    version = getattr(handle, "shomei_batch_abi_version", None)
    if version is None:
        raise RuntimeError("Rebuild the native scorer with scripts/build_deadline_native.ps1")
    version.argtypes = ()
    version.restype = c_int
    if version() != 9:
        raise RuntimeError("Rebuild the native scorer with scripts/build_deadline_native.ps1")
    score = handle.shomei_score_triplets
    score.argtypes = (c_void_p, c_void_p, c_int, c_void_p, c_int, c_double, c_void_p)
    score.restype = c_int
    score.fit_triplets = handle.shomei_fit_triplets
    score.fit_triplets.argtypes = (c_void_p, c_void_p, c_int, c_void_p, c_int, c_void_p)
    score.fit_triplets.restype = c_int
    draw_score = handle.shomei_score_draws
    draw_score.argtypes = (c_void_p, c_void_p, c_int, c_void_p, c_int, c_void_p, c_void_p,
                           c_void_p, c_int, c_int, c_double, c_int, c_void_p, c_void_p, c_void_p, c_int,
                           c_void_p)
    draw_score.restype = c_int
    score.draw_score = draw_score
    rank_args = (c_void_p, c_void_p, c_int, c_void_p, c_int, c_double, c_int, c_void_p, c_void_p)
    score.rank_triplets = handle.shomei_rank_triplets
    score.rank_triplets.argtypes = rank_args
    score.rank_triplets.restype = c_int
    score.rank_poses = handle.shomei_rank_poses
    score.rank_poses.argtypes = rank_args
    score.rank_poses.restype = None
    score.shortlist = handle.shomei_shortlist_triplets
    score.shortlist.argtypes = (c_void_p, c_void_p, c_int, c_void_p, c_int, c_double, c_void_p, c_int)
    score.shortlist.restype = c_int
    score.shortlist_poses = handle.shomei_shortlist_poses
    score.shortlist_poses.argtypes = score.shortlist.argtypes
    score.shortlist_poses.restype = None
    score.build_overlap_grid = handle.shomei_build_overlap_grid
    score.build_overlap_grid.argtypes = (c_void_p, c_int, c_double, c_void_p, c_int, c_void_p)
    score.build_overlap_grid.restype = None
    score.overlap_hits = handle.shomei_overlap_hits
    score.overlap_hits.argtypes = (c_void_p, c_int, c_void_p, c_void_p, c_double, c_void_p, c_int, c_void_p)
    score.overlap_hits.restype = c_int
    score.evidence_score = handle.shomei_evidence_score
    score.evidence_score.argtypes = (c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p, c_double)
    score.evidence_score.restype = c_double
    score.reassign_inliers = handle.shomei_reassign_inliers
    score.reassign_inliers.argtypes = (*score.evidence_score.argtypes, c_void_p, c_void_p)
    score.reassign_inliers.restype = c_int
    return score


class NativeBatch:
    def __init__(self, score, source, target, epsilon):
        self._score = score
        self.source = _points(source)
        self.target = _points(target)
        if self.target.shape != self.source.shape:
            raise ValueError("source and target must have the same N x 3 shape")
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.epsilon = epsilon
        self._pose = np.empty(15, dtype=np.float64)
        self._rank_mode = 0
        self._group_address = None
        self._finalists = None
        self._alternate_argument = None
        self._source_address = self.source.ctypes.data
        self._target_address = self.target.ctypes.data
        self._pose_address = self._pose.ctypes.data

    def prepare_ranking(self, mode, groups=None):
        if mode not in (0, 1, 2, 3):
            raise ValueError("Unknown native rank mode")
        if mode == 3:
            indices = np.asarray(groups)
            if (indices.shape != (len(self.source),) or not np.issubdtype(indices.dtype, np.integer)
                    or np.any((indices < 0) | (indices >= 256))):
                raise ValueError("Expected one group index in [0, 256) per match")
            self._groups = np.ascontiguousarray(indices, dtype=np.int32)
            self._group_address = self._groups.ctypes.data
        else:
            self._group_address = None
        self._finalists = None
        self._alternate_argument = None
        self._rank_mode = mode

    def fit_replay(self, samples):
        """Return valid offline replay poses in proposal order."""
        ids = _triplet_indices(samples)
        poses = np.empty((len(ids), 12), dtype=np.float64)
        valid = self._score.fit_triplets(self._source_address, self._target_address, len(self.source),
                                         ids.ctypes.data, len(ids), poses.ctypes.data)
        return poses[:valid]

    def evaluate(self, samples):
        """Update the reusable native result buffer and return the valid count."""
        ids = _triplet_indices(samples)
        if self._finalists is not None:
            valid = self._score.shortlist(
                self._source_address, self._target_address, len(self.source), ids.ctypes.data, len(ids),
                self.epsilon ** 2, self._finalists_address, len(self._finalists),
            )
            if valid:
                self._pose[:] = self._finalists[np.argmax(self._finalists[:, 14])]
            return valid
        if self._rank_mode:
            return self._score.rank_triplets(
                self._source_address, self._target_address, len(self.source), ids.ctypes.data, len(ids),
                self.epsilon ** 2, self._rank_mode, self._group_address, self._pose_address,
            )
        return self._score(self._source_address, self._target_address, len(self.source), ids.ctypes.data,
                           len(ids), self.epsilon ** 2, self._pose_address)

    def prepare_draws(self, pool, conflicts, *, unique):
        indices = np.asarray(pool)
        if (indices.ndim != 1 or (indices.size and not np.issubdtype(indices.dtype, np.integer))
                or np.any((indices < 0) | (indices >= len(self.source)))):
            raise ValueError("Expected valid correspondence indices in the proposal pool")
        size = len(indices)
        matrix = None if conflicts is None else np.ascontiguousarray(conflicts, dtype=np.uint8)
        if matrix is not None and matrix.shape != (size, size):
            raise ValueError("Expected one conflict row and column per pool vertex")
        seen = np.zeros((comb(size, 3) + 7) // 8, dtype=np.uint8) if unique else None
        progress = np.empty(2, dtype=np.int32)
        self._pool = np.array(indices, dtype=np.int32, copy=True)
        self._conflicts = matrix
        self._seen = seen
        self._progress = progress
        self._pool_address = self._pool.ctypes.data
        self._conflict_address = self._conflicts.ctypes.data if self._conflicts is not None else None
        self._seen_address = self._seen.ctypes.data if self._seen is not None else None
        self._progress_address = self._progress.ctypes.data

    def prepare_shortlist(self, capacity=4, *, alternates=None, alternate_capacity=0):
        if capacity < 1 or alternate_capacity < 0 or (alternate_capacity and self.epsilon == 0):
            raise ValueError("Use positive capacity and a positive tolerance for alternate scoring")
        self.prepare_ranking(1)
        self._finalists = np.full((capacity, 15), -1.0)
        self._finalists_address = self._finalists.ctypes.data
        self._alternate_argument = None
        if alternate_capacity:
            self._alternates = _alternatives(alternates, len(self.source))
            self._alternate_finalists = np.full((alternate_capacity, 15), -1.0)
            self._alternate_merits = np.full(alternate_capacity, -1.0)
            self._alternate_argument = byref(_AlternateShortlist(
                self._alternates.ctypes.data, self._alternate_finalists.ctypes.data,
                self._alternate_merits.ctypes.data, self._alternates.shape[1], alternate_capacity,
            ))

    def finalists(self):
        ranked = self._finalists[self._finalists[:, 14] >= 0]
        if self._alternate_argument is None:
            return ranked
        others = self._alternate_finalists[self._alternate_merits >= 0]
        return np.vstack((ranked, others))

    def inspect_shortlist(self, poses, capacity):
        poses = np.ascontiguousarray(poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 12 or not np.isfinite(poses).all():
            raise ValueError("Replay requires a finite N x 12 pose array")
        self.prepare_shortlist(capacity)
        self._score.shortlist_poses(
            self._source_address, self._target_address, len(self.source), poses.ctypes.data, len(poses),
            self.epsilon ** 2, self._finalists_address, capacity,
        )
        return self.finalists()

    def evaluate_draws(self, draws, fit_limit):
        """Screen bounded raw draws and return the raw, fitted and valid counts."""
        if self._rank_mode == 3:
            raise ValueError("Streaming draws do not support grouped ranking")
        draws = np.ascontiguousarray(draws, dtype=np.float64)
        if draws.ndim != 2 or draws.shape[1] != 3:
            raise ValueError("draws must be an N x 3 array")
        finalists = self._finalists
        valid = self._score.draw_score(
            self._source_address, self._target_address, len(self.source),
            self._pool_address, len(self._pool), self._conflict_address, self._seen_address,
            draws.ctypes.data, len(draws), fit_limit, self.epsilon, self._rank_mode,
            self._pose_address, self._progress_address, None if finalists is None else self._finalists_address,
            0 if finalists is None else len(finalists), self._alternate_argument,
        )
        return int(self._progress[0]), int(self._progress[1]), valid

    @property
    def rank(self):
        if self._rank_mode:
            return float(self._pose[14]), -float(self._pose[13])
        return int(self._pose[12]), -float(self._pose[13])

    def parameters(self):
        return self._pose.copy() if self._rank_mode else self._pose[:12].copy()

    def estimate(self, parameters):
        pose = Pose(parameters[:9].reshape(3, 3), parameters[9:12])
        consensus = _score_pose(self.source, self.target, self.epsilon, pose)
        if self._rank_mode:
            return replace(consensus, cost=float(parameters[13]), selection_score=float(parameters[14]))
        return consensus

    def rank_refits(self, rotation, translation):
        if rotation.shape != (len(rotation), 3, 3) or translation.shape != (len(rotation), 3):
            raise ValueError("Expected N x 3 x 3 rotations and N x 3 translations")
        if not len(rotation):
            return None
        poses = np.ascontiguousarray(np.concatenate((rotation.reshape(-1, 9), translation), axis=1),
                                     dtype=np.float64)
        self._score.rank_poses(
            self._source_address, self._target_address, len(self.source), poses.ctypes.data, len(poses),
            self.epsilon ** 2, self._rank_mode, self._group_address, self._pose_address,
        )
        return self.estimate(self.parameters())

    def score(self, samples):
        """Return the best pose and verified mask for this batch."""
        valid = self.evaluate(samples)
        if not valid:
            return None, 0, None
        return self.estimate(self.parameters()), valid, None


class OverlapGrid:
    """Radius lookup over the original target points for finalist validation."""

    def __init__(self, kernel, validation, target, radius):
        self._kernel = kernel
        self._validation = _points(validation)
        self._target = _points(target)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Overlap radius must be finite and positive")
        capacity = 1 << (2 * len(target)).bit_length()
        self._heads = np.empty(capacity, dtype=np.int32)
        self._links = np.empty(len(target), dtype=np.int32)
        self._grid_args = (self._target.ctypes.data, radius, self._heads.ctypes.data,
                           capacity, self._links.ctypes.data)
        kernel.build_overlap_grid(self._grid_args[0], len(target), *self._grid_args[1:])

    def hits(self, pose):
        pose = _pose_buffer(pose)
        return self._kernel.overlap_hits(self._validation.ctypes.data, len(self._validation),
                                         pose.ctypes.data, *self._grid_args)


class FinalistEvidence:
    """Bounded residual support from extra descriptor matches."""

    def __init__(self, kernel, source, primary, alternatives, epsilon):
        self._score = kernel.evidence_score
        self._reassign = kernel.reassign_inliers
        self._source = _points(source)
        self._primary = None if primary is None else _points(primary)
        if self._primary is not None and self._primary.shape != self._source.shape:
            raise ValueError("Each source needs a primary match")
        self._alternatives = _alternatives(alternatives, len(self._source))
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Evidence tolerance must be finite and positive")
        self._cutoff = epsilon ** 2
        self._args = (
            self._source.ctypes.data, None if self._primary is None else self._primary.ctypes.data,
            self._alternatives.ctypes.data, len(source), self._alternatives.shape[1],
        )

    def score(self, parameters):
        parameters = _pose_buffer(parameters)
        return self._score(*self._args, parameters.ctypes.data, self._cutoff)

    def reassign(self, parameters):
        if self._primary is None:
            raise ValueError("Reassignment requires primary matches")
        parameters = _pose_buffer(parameters)
        assigned = np.empty_like(self._primary)
        weights = np.empty(len(assigned))
        support = self._reassign(*self._args, parameters.ctypes.data, self._cutoff,
                                 assigned.ctypes.data, weights.ctypes.data)
        return assigned, weights if support >= 3 else None
