import unittest
from itertools import count
from unittest.mock import patch

import numpy as np

from shomei.adaptive_ransac import (
    _CertificateStream, _Expansion, _ReorderedStream, _certified_neighborhood, adaptive_ransac,
)
from shomei.registration import Pose, _draw_index, _hypothesis_batch, _score_pose


class AdaptiveRansacTests(unittest.TestCase):
    def test_guided_seeds_have_an_anchor_and_pass_all_conflicts(self):
        conflicts = np.zeros((12, 12), dtype=bool)
        conflicts[0, 1] = conflicts[1, 0] = True
        conflicts[4, 5] = conflicts[5, 4] = True
        rng = np.random.default_rng(11)
        stream = _CertificateStream(conflicts, rng.random((9216, 3)), unique=True)
        explored = stream.explore(20)
        anchors = np.array([0, 1, 2])
        guided = stream.guide(20, anchors, mixed=True)
        self.assertEqual(len(guided), 20)
        self.assertTrue(np.isin(guided[:, 0], anchors).all())
        a, b, c = guided.T
        self.assertFalse((conflicts[a, b] | conflicts[a, c] | conflicts[b, c]).any())
        unordered = np.sort(np.vstack((explored, guided)), axis=1)
        self.assertEqual(len(np.unique(unordered, axis=0)), len(unordered))

    def test_no_guidance_when_the_incumbent_has_fewer_than_three_anchors(self):
        stream = _CertificateStream(np.zeros((5, 5), dtype=bool),
                                    np.random.default_rng(1).random((9216, 3)), unique=True)
        self.assertEqual(stream.guide(10, np.array([0, 2]), mixed=True).shape, (0, 3))

    def test_conditioned_third_vertices_are_compatible_with_both_anchors(self):
        rng = np.random.default_rng(10)
        source = rng.normal(size=(14, 3))
        lengths = np.linalg.norm(source[:, None] - source[None], axis=2)
        conflicts = np.zeros_like(lengths, dtype=bool)
        conflicts[:4, 4] = conflicts[4, :4] = True
        anchors = np.arange(4)
        stream = _CertificateStream(conflicts, rng.random((9216, 3)), unique=True, distances=(lengths, lengths))
        guided = stream.guide(14, anchors, mixed=True)
        self.assertEqual(len(guided), 14)
        self.assertTrue(np.isin(guided[:, :2], anchors).all())
        self.assertNotIn(4, guided[:, 2])
        self.assertFalse((np.diff(np.sort(guided, axis=1), axis=1) == 0).any())

    def test_reordering_fits_the_original_compatible_seeds_at_most_once(self):
        rng = np.random.default_rng(16)
        stream = _ReorderedStream(np.zeros((7, 7), dtype=bool), rng.random((8192, 3)), alternate=False)
        stream.update(np.arange(4))
        first, guided = stream.take(18, use_feedback=True)
        rest, _ = stream.take(100, use_feedback=False)
        self.assertGreater(guided, 0)
        unordered = np.sort(np.vstack((first, rest)), axis=1)
        self.assertEqual(len(np.unique(unordered, axis=0)), 35)
        self.assertEqual(len(unordered), 35)

    def test_pool_expansion_uses_a_near_nonmutual_match_as_the_third_vertex(self):
        rng = np.random.default_rng(12)
        source = rng.normal(size=(12, 3))
        pose = Pose(np.eye(3), np.array([0.2, -0.5, 0.1]))
        target = pose.apply(source)
        target[9:] += 3
        pool = np.arange(5)
        expansion = _Expansion(source, target, pool, rng.random((16384, 3)), 0.10)
        expansion.update(_score_pose(source, target, 0.10, pose))
        guided = expansion.guide(16)
        self.assertEqual(len(guided), 16)
        self.assertTrue(np.isin(guided[:, :2], pool).all())
        self.assertTrue(np.isin(guided[:, 2], np.arange(5, 9)).all())

    def test_certificate_refit_excludes_near_matches_that_conflict_with_an_anchor(self):
        source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=float)
        target = source.copy()
        target[:, 0] += [-0.09, -0.09, -0.09, 0.14, 0.01]
        winner = _score_pose(source, target, 0.10, Pose(np.eye(3), np.zeros(3)))
        indices = _certified_neighborhood(source, target, 0.10, np.arange(3), winner)
        np.testing.assert_array_equal(indices, [0, 1, 2, 4])

    def test_adaptive_solver_spends_fits_on_guidance_after_initial_exploration(self):
        rng = np.random.default_rng(4)
        source = rng.normal(size=(10, 3))
        target = source + [0.2, -0.4, 0.1]
        ticks = count()
        with patch("shomei.adaptive_ransac.perf_counter", side_effect=lambda: next(ticks) * 1e-6):
            result = adaptive_ransac(source, target, 0.1, np.arange(len(source)), rng.random((16384, 3)),
                                     sampler="one_anchor")
        self.assertGreater(result.guided_fits, 0)
        self.assertTrue(result.fit.inliers.all())

    def test_mutual_anchor_pose_can_differ_from_the_full_consensus_winner(self):
        source = np.vstack((np.zeros(3), np.eye(3), 3 + np.eye(3)))
        target = source.copy()
        target[4:] += [2, 3, 4]
        winner, count, guide = _hypothesis_batch(source, target, 0.1, np.array([[0, 1, 2], [4, 5, 6]]),
                                                 np.array([4, 5, 6]))
        self.assertEqual(count, 2)
        self.assertEqual(winner.support, 4)
        np.testing.assert_array_equal(np.flatnonzero(guide.mask), [4, 5, 6])

        weighted, _, _ = _hypothesis_batch(source, target, 0.1, np.array([[0, 1, 2], [4, 5, 6]]),
                                            np.array([4, 5, 6]), mutual_bonus=2)
        self.assertEqual(weighted.weighted_support, 9)
        np.testing.assert_array_equal(np.flatnonzero(weighted.mask), [4, 5, 6])

    def test_guidance_accepts_boundary_draws(self):
        rng = np.random.default_rng(5)
        draws = np.vstack((rng.random((8192, 3)), np.ones((1024, 3))))
        stream = _CertificateStream(np.zeros((12, 12), dtype=bool), draws, unique=True)
        self.assertEqual(stream.guide(20, np.array([2, 4, 6]), mixed=True).shape, (0, 3))

        source = rng.normal(size=(14, 3))
        lengths = np.linalg.norm(source[:, None] - source[None], axis=2)
        tail = rng.random((1024, 3))
        tail[0::2, 1] = 1.0
        conditioned = _CertificateStream(np.zeros((14, 14), dtype=bool), np.vstack((draws[:8192], tail)),
                                         unique=True, distances=(lengths, lengths))
        guided = conditioned.guide(8, np.arange(6), mixed=True)
        self.assertEqual(len(guided), 8)
        self.assertTrue(np.isin(guided[:, :2], np.arange(6)).all())
        self.assertFalse((np.diff(np.sort(guided, axis=1), axis=1) == 0).any())

        pose = Pose(np.eye(3), np.array([0.2, -0.5, 0.1]))
        target = pose.apply(source)
        target[9:] += 3
        expansion = _Expansion(source, target, np.arange(5), draws, 0.10)
        expansion.update(_score_pose(source, target, 0.10, pose))
        self.assertEqual(expansion.guide(16).shape, (0, 3))

    def test_adaptive_solver_handles_full_streams_at_the_draw_boundary(self):
        rng = np.random.default_rng(6)
        source = rng.normal(size=(10, 3))
        target = source + [0.2, -0.4, 0.1]
        draws = np.vstack((rng.random((8192, 3)), np.ones((8192, 3))))
        for sampler, confidence in (("mutual_anchors", None), ("confidence_adaptive", np.linspace(1, 0, len(source)))):
            with self.subTest(sampler=sampler):
                ticks = count()
                with patch("shomei.adaptive_ransac.perf_counter", side_effect=lambda: next(ticks) * 1e-6):
                    result = adaptive_ransac(source, target, 0.1, np.arange(len(source)), draws,
                                             sampler=sampler, confidence=confidence)
                self.assertTrue(result.fit.inliers.all())

    def test_invalid_draw_indices_and_confidence_are_rejected(self):
        source = np.random.default_rng(7).normal(size=(6, 3))
        draws = np.random.default_rng(8).random((256, 3))
        np.testing.assert_array_equal(_draw_index(np.array([1.5, -1.0]), 4), [3, 0])
        with self.assertRaisesRegex(ValueError, "out of range"):
            adaptive_ransac(source, source, 0.1, [-1, 0, 1, 2], draws, sampler="fast_filter")
        with self.assertRaisesRegex(ValueError, "integer pool"):
            adaptive_ransac(source, source, 0.1, [0.0, 1.0, 2.0], draws, sampler="fast_filter")
        with self.assertRaisesRegex(ValueError, "one finite value per source point"):
            adaptive_ransac(source, source, 0.1, np.arange(len(source)), draws, sampler="confidence_filter",
                            confidence=np.ones(3))
        with self.assertRaisesRegex(ValueError, "one finite value per source point"):
            adaptive_ransac(source, source, 0.1, np.arange(len(source)), draws, sampler="confidence_filter",
                            confidence=np.array([1.0, np.nan, 0.5, 0.5, 0.5, 0.5]))


if __name__ == "__main__":
    unittest.main()
