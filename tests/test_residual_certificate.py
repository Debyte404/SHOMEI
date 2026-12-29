import unittest

import numpy as np

from shomei.certificate import certify_residuals
from shomei.registration import (Pose, _draw_index, _sample_pool, certificate_ransac, pose_errors, ransac,
                                 ransac_result)


class ResidualCertificateTests(unittest.TestCase):
    def test_repeated_targets_can_both_be_inliers(self):
        source = np.array([[0., 0., 0.], [0.04, 0., 0.]])
        target = np.repeat([[0.02, 0., 0.]], 2, axis=0)
        self.assertEqual(certify_residuals(source, target, 0.03).bound, 0)

    def test_clique_improves_on_disjoint_pairs(self):
        source = np.eye(3)
        target = np.zeros_like(source)
        c = certify_residuals(source, target, 0.1)
        self.assertEqual(c.pair_bound, 1)
        self.assertEqual(c.bound, 2)
        self.assertEqual(c.inlier_upper, 1)

    def test_witnesses_are_disjoint_and_sound_under_pose(self):
        rng = np.random.default_rng(43)
        pose = Pose(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.ones(3))
        for count in (0, 1, 2, 4, 16, 32):
            source = rng.normal(size=(count, 3))
            for _ in range(10):
                target = pose.apply(source) + rng.uniform(-0.04, 0.04, (count, 3))
                target[::3] = rng.normal(size=(len(target[::3]), 3))
                c = certify_residuals(source, target, 0.1)
                seen = set()
                for clique in c.witnesses:
                    self.assertTrue(seen.isdisjoint(clique))
                    seen.update(clique)
                    p, q = source[list(clique)], target[list(clique)]
                    i, j = np.triu_indices(len(clique), 1)
                    differences = np.linalg.norm(p[i] - p[j], axis=1) - np.linalg.norm(q[i] - q[j], axis=1)
                    self.assertTrue((np.abs(differences) > 0.2).all())
                self.assertEqual(c.bound, sum(len(clique) - 1 for clique in c.witnesses))
                self.assertLessEqual(c.bound, np.count_nonzero(pose.residuals(source, target) > 0.1))

    def test_threshold_boundary_has_no_conflict(self):
        p = np.array([[-1., 0., 0.], [1., 0., 0.]])
        q = np.array([[-0.75, 0., 0.], [0.75, 0., 0.]])
        self.assertEqual(certify_residuals(p, q, 0.25).bound, 0)


class RegistrationTests(unittest.TestCase):
    def test_certificate_ransac_resamples_inside_the_baseline_fit_budget(self):
        source = np.vstack((np.zeros(3), np.eye(3)))
        target = source + [0.2, -0.4, 0.7]
        target[-1] += 10
        pool = np.arange(len(source))
        draws = (np.array([[0, 1, 3], [0, 1, 2], [2, 1, 0]]) + 0.5) / len(pool)
        baseline = ransac_result(source, target, 0.1, draws[:1], pool)
        filtered = certificate_ransac(source, target, 0.1, draws[:1], pool, fit_budget=1)
        resampled = certificate_ransac(source, target, 0.1, draws, pool, fit_budget=1)
        self.assertIsNone(filtered.pose)
        self.assertEqual(resampled.fitted_hypotheses, baseline.fitted_hypotheses)
        self.assertEqual(resampled.compatible_proposals, 2)
        self.assertEqual(resampled.pool_inlier_upper, 3)
        np.testing.assert_array_equal(resampled.inliers, [True, True, True, False])

    def test_certificate_ransac_has_no_seed_when_the_pool_is_infeasible(self):
        source = np.eye(3)
        target = np.zeros_like(source)
        draws = np.random.default_rng(1).random((64, 3))
        result = certificate_ransac(source, target, 0.1, draws, np.arange(3), fit_budget=32)
        self.assertIsNone(result.pose)
        self.assertEqual(result.pool_inlier_upper, 1)
        self.assertEqual(result.fitted_hypotheses, 0)

    def test_ransac_recovers_source_to_target_pose(self):
        rng = np.random.default_rng(8)
        source = rng.normal(size=(32, 3))
        reference = Pose(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.2, 0.4, -1.]))
        target = reference.apply(source)
        target[::3] += 5
        estimate, mask = ransac(source, target, 0.01, rng.random((64, 3)), np.arange(len(source)))
        self.assertEqual(mask.sum(), 21)
        np.testing.assert_allclose(pose_errors(estimate, reference), [0, 0], atol=1e-5)
        self.assertAlmostEqual(np.linalg.det(estimate.rotation), 1)

    def test_degenerate_correspondences_return_no_pose(self):
        pts = np.repeat([[1., 0., 0.]], 6, axis=0)
        triplets = np.random.default_rng(1).random((64, 3))
        pose, mask = ransac(pts, pts, 0.1, triplets, np.arange(len(pts)))
        self.assertIsNone(pose)
        self.assertFalse(mask.any())

    def test_draw_index_clamps_out_of_range_and_boundary_draws(self):
        np.testing.assert_array_equal(_draw_index(np.array([0.0, 0.5, 1.0, 2.0, -1.0]), 4), [0, 2, 3, 3, 0])
        np.testing.assert_array_equal(_draw_index(np.array([[1.0, 0.0]]), np.array([[3], [5]])), [[2, 0], [4, 0]])

    def test_nonfinite_draws_cannot_become_negative_indices(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                _sample_pool([[0, 0.5, value]], 3)

    def test_invalid_correspondences_outside_pool_and_negative_tolerance(self):
        source = np.vstack((np.eye(3), np.zeros(3)))
        broken = source.copy()
        broken[-1, 0] = np.nan
        for target, epsilon in ((broken, 0.1), (source[:1], 0.1), (source, -0.1)):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                ransac_result(source, target, epsilon, [[0, 0.5, 1]], np.arange(3))

    def test_draw_shape_and_clipped_duplicates(self):
        samples, distinct = _sample_pool(np.array([[0.0, 2.0, 1.0]]), 5)
        np.testing.assert_array_equal(samples, [[0, 4, 4]])
        self.assertFalse(distinct.any())
        with self.assertRaises(ValueError):
            _sample_pool(np.ones((4, 2)), 5)

    def test_invalid_pool_indices_are_rejected(self):
        source = np.random.default_rng(0).normal(size=(5, 3))
        draws = np.random.default_rng(1).random((10, 3))
        for pool, message in (([-1, 0, 1, 2], "out of range"), ([0, 1, 2, 9], "out of range"),
                              ([0.0, 1.0, 2.0], "integer pool")):
            with self.subTest(pool=pool):
                with self.assertRaisesRegex(ValueError, message):
                    ransac_result(source, source, 0.1, draws, pool)
                with self.assertRaisesRegex(ValueError, message):
                    certificate_ransac(source, source, 0.1, draws, pool, fit_budget=5)
