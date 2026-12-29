import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shomei.certificate import _residual_conflicts
from shomei.deadline_refit import _local_weights, _search_draws, bounded_ransac
from shomei.native_batch import FinalistEvidence, NativeBatch, OverlapGrid, load_native_batch
from shomei.registration import Pose, _fit_weighted_rigid, _hypothesis_batch, _score_pose, fit_rigid


class DeadlineRefitTests(unittest.TestCase):
    def test_weighted_batch_agrees_with_repeated_rows(self):
        rng = np.random.default_rng(43)
        source = rng.normal(size=(12, 3))
        target = rng.normal(size=(12, 3))
        weights = rng.integers(0, 4, size=(3, len(source)))
        rotations, translations, _ = _fit_weighted_rigid(source, target, weights)
        for i, weight in enumerate(weights):
            rows = np.repeat(np.arange(len(source)), weight)
            rotation, translation, _ = fit_rigid(source[rows], target[rows])
            np.testing.assert_allclose(rotations[i], rotation, atol=1e-12)
            np.testing.assert_allclose(translations[i], translation, atol=1e-12)

    def test_local_weights_drop_conflicting_nonmutual_matches(self):
        source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=float)
        target = source.copy()
        target[:, 0] += [-0.09, -0.09, -0.09, 0.14, 0.01]
        winner = _score_pose(source, target, 0.1, Pose(np.eye(3), np.zeros(3)))
        weights = _local_weights(source, target, 0.1, np.arange(3), winner, robust=True)
        self.assertEqual(weights.shape, (3, len(source)))
        self.assertTrue((weights[:, 3] == 0).all())
        self.assertGreater(weights[2, 4], weights[2, 0])

    def test_late_fit_batch_keeps_the_previously_verified_pose(self):
        rng = np.random.default_rng(12)
        source = rng.normal(size=(8, 3))
        target = source + [0.2, -0.4, 0.7]
        draws = np.tile([0.01, 0.15, 0.30], (256, 1))
        clock = 0.0
        calls = 0

        def tick():
            nonlocal clock
            clock += 0.00001
            return clock

        def batch(*args):
            nonlocal clock, calls
            calls += 1
            clock += 0.0002 if calls == 1 else 0.003
            return _hypothesis_batch(*args)

        with patch("shomei.deadline_refit.perf_counter", side_effect=tick), patch(
            "shomei.deadline_refit._hypothesis_batch", side_effect=batch
        ):
            result = bounded_ransac(source, target, 0.1, np.arange(len(source)), draws, sampler="bounded_robust")
        self.assertEqual(result.fit.scored_hypotheses, 16)
        self.assertGreater(result.fit.fitted_hypotheses, result.fit.scored_hypotheses)
        self.assertEqual(result.local_fits, 0)
        self.assertTrue(result.fit.inliers.all())

    def test_a_later_winner_does_not_overwrite_the_saved_checkpoint(self):
        class Scorer:
            round = 0

            def evaluate_draws(self, draws, fit_limit):
                self.round += 1
                count = min(len(draws), fit_limit)
                return count, count, count

            @property
            def rank(self):
                return self.round, 0

            def parameters(self):
                return np.full(12, self.round)

        clock = iter(np.arange(100) * 1e-6)
        with patch("shomei.deadline_refit.perf_counter", side_effect=lambda: next(clock)):
            result = _search_draws(Scorer(), np.zeros((64, 3)), 0.001, 0.002, checkpoint_after=16)
        self.assertEqual(result.scored, 64)
        np.testing.assert_array_equal(result.checkpoint, np.ones(12))
        self.assertGreater(result.parameters[0], result.checkpoint[0])


@unittest.skipUnless(Path(".cache/deadline_native/rigid_batch.dll").is_file(), "optional x64 scorer has not been built")
class NativeBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = load_native_batch(".cache/deadline_native/rigid_batch.dll")

    def test_native_buffers_reject_invalid_shapes_before_dispatch(self):
        points = np.eye(3)
        batch = NativeBatch(self.kernel, points, points, 0.1)
        with self.assertRaises(ValueError):
            batch.prepare_shortlist(0)
        with self.assertRaises(ValueError):
            batch.prepare_shortlist(3, alternates=points, alternate_capacity=1)
        with self.assertRaises(ValueError):
            batch.inspect_shortlist(np.ones((4, 11)), 3)
        with self.assertRaises(ValueError):
            batch.prepare_draws([0, 1, 2**32 + 2], None, unique=False)
        with self.assertRaises(ValueError):
            OverlapGrid(self.kernel, points, points[:, :2], 0.1)
        with self.assertRaises(ValueError):
            FinalistEvidence(self.kernel, points, points, points[:2, None, :], 0.1)
        reverse = FinalistEvidence(self.kernel, points, None, points[:, None, :], 0.1)
        with self.assertRaises(ValueError):
            reverse.reassign(np.zeros(12))
        with self.assertRaises(ValueError):
            reverse.score(np.zeros(11))

    def test_native_replay_accepts_noncontiguous_float32_inputs(self):
        points = np.eye(3)
        batch = NativeBatch(self.kernel, points, points, 0.1)
        storage = np.zeros((2, 24), dtype=np.float32)
        storage[:, :18:2] = np.eye(3).ravel()
        rows = batch.inspect_shortlist(storage[:, ::2], 3)
        self.assertEqual(rows.shape, (1, 15))
        self.assertEqual(rows[0, 12], 3)

    def test_replay_and_scoring_reject_lossy_index_casts(self):
        points = np.eye(3, dtype=np.float32)
        batch = NativeBatch(self.kernel, points, points, 0.1)
        for samples in ([[0, 1, 2**32 + 2]], [[0, 1, 2.5]], [[0, 1]]):
            for method in (batch.evaluate, batch.fit_replay):
                with self.subTest(samples=samples, method=method), self.assertRaises(ValueError):
                    method(samples)
        poses = batch.fit_replay([[0, 1, -1], [0, 1, 2]])
        self.assertEqual(poses.shape, (1, 12))
        np.testing.assert_allclose(poses[0, :9].reshape(3, 3), np.eye(3), atol=1e-12)

    def test_planar_three_point_solver_matches_the_reference_fit(self):
        rng = np.random.default_rng(74)
        source = rng.normal(size=(100, 3))
        target = rng.normal(size=(100, 3))
        samples = rng.integers(0, len(source), size=(30, 3))
        scorer = NativeBatch(self.kernel, source, target, 0.20)
        for sample in samples:
            expected, valid, _ = _hypothesis_batch(source, target, 0.20, sample[None, :])
            actual, scored, _ = scorer.score(sample[None, :])
            self.assertEqual(scored, valid)
            if expected is not None:
                np.testing.assert_allclose(actual.pose.rotation, expected.pose.rotation, atol=1e-11)
                np.testing.assert_allclose(actual.pose.translation, expected.pose.translation, atol=1e-11)
                np.testing.assert_array_equal(actual.mask, expected.mask)
                self.assertAlmostEqual(np.linalg.det(actual.pose.rotation), 1)

    def test_invalid_indices_and_collinear_seeds_are_discarded(self):
        source = np.arange(5, dtype=float)[:, None] * np.array([[1, 0, 0]])
        target = source + [0.2, 0.1, -0.1]
        scorer = NativeBatch(self.kernel, source, target, 0.1)
        result, valid, _ = scorer.score(np.array([[0, 1, 2], [0, 1, -1], [0, 1, len(source)]]))
        self.assertIsNone(result)
        self.assertEqual(valid, 0)

    def test_triplets_and_refits_use_the_same_ranking(self):
        source = np.random.default_rng(24).normal(size=(14, 3))
        target = source.copy()
        target[3:8, 0] += 0.095
        target[8:, 0] += 1.0
        samples = np.array([[0, 1, 2], [8, 9, 10]])
        rotations = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
        translations = np.array([[0., 0., 0.], [1., 0., 0.]])
        groups = np.repeat(np.arange(7), [8, 1, 1, 1, 1, 1, 1])
        scorer = NativeBatch(self.kernel, source, target, 0.1)
        baseline, _, _ = scorer.score(samples)
        self.assertEqual(baseline.support, 8)
        for mode in (1, 2, 3):
            with self.subTest(mode=mode):
                scorer.prepare_ranking(mode, groups)
                winner, valid, _ = scorer.score(samples)
                refit = scorer.rank_refits(rotations, translations)
                self.assertEqual(valid, 2)
                self.assertEqual(winner.support, 6)
                self.assertAlmostEqual(winner.rank[0], refit.rank[0])
                np.testing.assert_array_equal(winner.mask, refit.mask)

    def test_overlap_grid_counts_the_same_neighbors_as_brute_force(self):
        rng = np.random.default_rng(29)
        validation = rng.uniform(-1, 1, (64, 3))
        target = rng.uniform(-1, 1, (1000, 3))
        radius = 0.15
        grid = OverlapGrid(self.kernel, validation, target, radius)
        for translation in ([0, 0, 0], [-0.29, 0.31, 0.21], [4, 5, 6]):
            residuals = np.linalg.norm(validation[:, None] + translation - target, axis=2)
            expected = np.any(residuals <= radius, axis=1).sum()
            pose = np.concatenate((np.eye(3).ravel(), translation))
            self.assertEqual(grid.hits(pose), expected)

    def test_alternative_evidence_only_adds_the_best_improvement_per_point(self):
        source = np.zeros((3, 3))
        primary = np.array([[0., 0, 0], [0.05, 0, 0], [0.2, 0, 0]])
        alternatives = np.zeros((3, 2, 3))
        score = FinalistEvidence(self.kernel, source, primary, alternatives, 0.1)
        pose = np.concatenate((np.eye(3).ravel(), np.zeros(3)))
        self.assertAlmostEqual(score.score(pose), 2.25)
        assigned, weights = score.reassign(pose)
        np.testing.assert_array_equal(assigned, source)
        np.testing.assert_allclose(weights, [1.0, 0.75, 0.75])

    def test_alternate_shortlist_keeps_a_pose_with_weaker_forward_support(self):
        source = np.random.default_rng(27).normal(size=(12, 3))
        alternative = source + [1, 0, 0]
        matched = source.copy()
        matched[7:] = alternative[7:]
        draws = (np.array([[1, 2, 3], [7, 8, 9]]) + 0.5) / len(source)
        batch = NativeBatch(self.kernel, source, matched, 0.1)
        batch.prepare_shortlist(capacity=1, alternates=alternative[:, None, :], alternate_capacity=1)
        batch.prepare_draws(np.arange(len(source)), None, unique=False)
        self.assertEqual(batch.evaluate_draws(draws, 2), (2, 2, 2))
        np.testing.assert_allclose(batch.finalists()[:, 9], [0.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(batch.parameters()[9], 0)

    def test_draw_screening_resumes_and_skips_permutations_across_batches(self):
        rng = np.random.default_rng(12)
        source = rng.normal(size=(7, 3))
        target = source + [0.1, 0.3, -0.2]
        pool = np.arange(7)
        conflicts = np.zeros((7, 7), dtype=bool)
        conflicts[0, 3] = conflicts[3, 0] = True
        indices = np.array([[2, 1, 0], [0, 1, 2], [0, 1, 3], [3, 4, 5], [6, 5, 4]])
        draws = (indices + 0.5) / len(pool)
        scorer = NativeBatch(self.kernel, source, target, 0.1)
        scorer.prepare_draws(pool, conflicts, unique=True)
        consumed, fitted, valid = scorer.evaluate_draws(draws, 1)
        self.assertEqual((consumed, fitted, valid), (1, 1, 1))
        self.assertEqual(scorer.evaluate_draws(draws[consumed:], 8), (4, 2, 2))
        self.assertEqual(scorer.rank[0], len(source))
        scorer.prepare_draws(pool, conflicts, unique=False)
        self.assertEqual(scorer.evaluate_draws(draws, 8), (5, 4, 4))

    def test_streamed_soft_ranking_agrees_with_precomputed_conflicts(self):
        rng = np.random.default_rng(34)
        source = rng.normal(size=(40, 3))
        target = source + [0.2, -0.4, 0.1] + rng.normal(scale=0.075, size=source.shape)
        target[::3] += [0.3, 1.0, -0.3]
        pool = np.arange(0, len(source), 2)
        draws = rng.random((512, 3))
        epsilon = 0.1
        precomputed = NativeBatch(self.kernel, source, target, epsilon)
        streamed = NativeBatch(self.kernel, source, target, epsilon)
        precomputed.prepare_ranking(1)
        streamed.prepare_ranking(1)
        precomputed.prepare_draws(pool, _residual_conflicts(source[pool], target[pool], epsilon), unique=False)
        streamed.prepare_draws(pool, None, unique=False)
        self.assertEqual(streamed.evaluate_draws(draws, 32), precomputed.evaluate_draws(draws, 32))
        np.testing.assert_array_equal(streamed.parameters(), precomputed.parameters())

    def test_streamed_shortlist_keeps_distinct_pose_candidates(self):
        source = np.random.default_rng(33).normal(size=(12, 3))
        target = source.copy()
        target[6:, 0] += 1.0
        draws = (np.array([[0, 1, 2], [6, 7, 8], [1, 2, 3]]) + 0.5) / len(source)
        poses = NativeBatch(self.kernel, source, target, 0.1)
        poses.prepare_shortlist(capacity=3)
        poses.prepare_draws(np.arange(len(source)), None, unique=False)
        self.assertEqual(poses.evaluate_draws(draws, 3), (3, 3, 3))
        finalists = poses.finalists()
        self.assertEqual(len(finalists), 2)
        np.testing.assert_allclose(np.sort(finalists[:, 9]), [0, 1], atol=1e-12)
        replayed = poses.inspect_shortlist(finalists[:, :12].copy(), 3)
        np.testing.assert_array_equal(replayed, finalists)

    def test_deferred_scoring_refines_the_winning_native_pose(self):
        rng = np.random.default_rng(7)
        source = rng.normal(size=(32, 3))
        translation = np.array([-0.3, 0.4, 0.7])
        target = source + translation
        target[::5] += 3
        tick = iter(np.arange(2000) * 1e-6)
        with patch("shomei.deadline_refit.perf_counter", side_effect=lambda: next(tick)):
            result = bounded_ransac(source, target, 0.1, np.arange(len(source)), rng.random((8192, 3)),
                                    sampler="native_fused", tail_margin_ms=1.75, native_kernel=self.kernel)
        self.assertEqual(int(result.fit.inliers.sum()), 25)
        self.assertGreater(result.fit.scored_hypotheses, 0)
        np.testing.assert_allclose(result.fit.pose.translation, translation, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
