import unittest
from unittest.mock import patch

import numpy as np

from shomei.budget_ransac import _compatible_triplets, _sample_batches, _samples, timed_ransac


class TimedRansacTests(unittest.TestCase):
    def test_direct_sampler_rejects_nonfinite_and_malformed_draws(self):
        for draws in ([[np.nan, 0.1, 0.2]], [[0.1, np.inf, 0.2]], [[0.1, 0.2]]):
            with self.subTest(draws=draws), self.assertRaises(ValueError):
                _compatible_triplets(np.zeros((3, 3), dtype=bool), draws, prefer_supported=True)

    def test_boundary_draw_selects_a_valid_triangle(self):
        conflict = np.zeros((3, 3), dtype=bool)
        for supported in (False, True):
            result = _compatible_triplets(conflict, np.ones((2, 3)), prefer_supported=supported)
            np.testing.assert_array_equal(result, [[0, 1, 2]])

    def test_compatible_samplers_emit_each_triangle_only_once(self):
        conflict = np.ones((5, 5), dtype=bool)
        for a, b in [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (3, 4)]:
            conflict[a, b] = conflict[b, a] = False
        draws = np.random.default_rng(5).random((100, 3))
        for supported in (False, True):
            samples = _compatible_triplets(conflict, draws, prefer_supported=supported)
            self.assertEqual(len(samples), 2)
            self.assertEqual({tuple(triangle) for triangle in samples}, {(0, 1, 2), (0, 1, 3)})

    def test_compatible_sampler_handles_triangle_free_graph(self):
        conflict = np.array([[True, False, True], [False, True, False], [True, False, True]])
        samples = _compatible_triplets(conflict, np.zeros((8, 3)), prefer_supported=True)
        self.assertEqual(samples.shape, (0, 3))

    def test_refill_skips_repeated_seeds_across_proposal_blocks(self):
        source = np.vstack((np.zeros(3), np.eye(3)))
        repeated = np.tile([0.1, 0.4, 0.6], (2048, 1))
        draws = np.vstack((repeated, [0.6, 0.4, 0.1], [0.1, 0.4, 0.9]))
        batches = list(_sample_batches(source, source, 0.10, np.arange(4), draws, "certificate_refill"))
        self.assertEqual(len(batches), 2)
        np.testing.assert_array_equal(batches[0], [[0, 1, 2]])
        np.testing.assert_array_equal(batches[1], [[0, 1, 3]])

    def test_fast_filter_matches_the_original_candidate_stream(self):
        rng = np.random.default_rng(42)
        source = rng.normal(size=(16, 3))
        draws = rng.random((8192, 3))
        pool = np.arange(len(source))
        for target in (source + 1, rng.normal(size=source.shape), np.zeros_like(source)):
            original = _samples(source, target, 0.10, pool, draws, "certificate_rejection")
            faster = _samples(source, target, 0.10, pool, draws, "certificate_fast_filter")
            np.testing.assert_array_equal(original, faster)

    @patch("shomei.budget_ransac.perf_counter", side_effect=[0.0, 0.0001, 0.001, 0.0011, 0.006])
    def test_late_batch_does_not_enter_consensus(self, _):
        source = np.eye(3)
        target = source + [0.3, -0.6, 1.2]
        draws = np.tile([0.1, 0.4, 0.8], (150, 1))
        result = timed_ransac(source, target, 0.10, np.arange(3), draws, sampler="mutual", budget_ms=5.3)
        self.assertEqual(result.fitted_hypotheses, 128)
        self.assertEqual(result.scored_hypotheses, 64)
        np.testing.assert_array_equal(result.inliers, [True, True, True])

    def test_invalid_pool_indices_are_rejected(self):
        source = np.eye(3)
        draws = np.random.default_rng(0).random((16, 3))
        with self.assertRaisesRegex(ValueError, "out of range"):
            timed_ransac(source, source, 0.1, [-1, 0, 1], draws, sampler="mutual", budget_ms=5.3)
        with self.assertRaisesRegex(ValueError, "out of range"):
            timed_ransac(source, source, 0.1, [0, 1, 3], draws, sampler="mutual", budget_ms=5.3)
        with self.assertRaisesRegex(ValueError, "integer pool"):
            timed_ransac(source, source, 0.1, [0.0, 1.0, 2.0], draws, sampler="mutual", budget_ms=5.3)

    def test_boundary_draws_are_supported_by_direct_samplers(self):
        conflict = np.zeros((3, 3), dtype=bool)
        np.testing.assert_array_equal(_compatible_triplets(conflict, np.ones((2, 3)), prefer_supported=True),
                                      [[0, 1, 2]])
        np.testing.assert_array_equal(_compatible_triplets(conflict, np.full((2, 3), 2.0), prefer_supported=False),
                                      [[0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
