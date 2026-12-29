import unittest
import warnings
import numpy as np
from shomei.rgbd import build_pairs, evaluate_candidates

class RGBDTests(unittest.TestCase):
    def test_identity_unique_and_shuffle(self):
        depth = np.ones((48,64))
        k = np.array([[50.,0,31.5],[0,50.,23.5],[0,0,1.]])
        p = build_pairs(depth, depth, k, np.eye(4), 0.001, 7, 4, 32)
        self.assertEqual(len(p.truth),32)
        self.assertEqual(len(set(p.truth)),32)
        np.testing.assert_allclose(p.source, p.target[p.truth])
        np.testing.assert_array_equal(p.source_xy, p.target_xy[p.truth])
        self.assertFalse(np.array_equal(p.truth,np.arange(32)))

    def test_translation_checks_depth_and_bounds(self):
        d = np.ones((48,64))
        k = np.array([[50.,0,31.5],[0,50.,23.5],[0,0,1.]])
        t = np.eye(4); t[0,3] = 0.04
        p = build_pairs(d, d, k, t, 0.002, 9, 4, 32)
        np.testing.assert_allclose(p.source + [0.04,0,0],p.target[p.truth],atol=1e-12)
        pred = np.zeros(len(p.truth),dtype=int)
        rows, selections = evaluate_candidates(p, {"baseline": (pred, 0.2), "perfect": (p.truth, 0.3)}, 0.002)
        self.assertEqual(rows["baseline"]["collision_bound"],31)
        self.assertEqual(rows["perfect"]["wrong"],0)
        self.assertEqual(selections["combined"],"perfect")
        self.assertEqual(selections["collision"],"perfect")

    def test_invalid_depth_skips_pair(self):
        d = np.zeros((48,64))
        k = np.array([[50.,0,31.5],[0,50.,23.5],[0,0,1.]])
        with self.assertRaises(ValueError):
            build_pairs(d,d,k,np.eye(4),0.001,0,4,32)

    def test_extreme_projection_is_filtered_before_integer_cast(self):
        k = np.array([[50.,0,31.5],[0,50.,23.5],[0,0,1.]])
        t = np.eye(4); t[0,3] = 1.0
        for depth in (1e-30, 1e-310):
            d = np.full((48,64), depth)
            with self.subTest(depth=depth), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with self.assertRaisesRegex(ValueError, "Fewer than two unique reference matches"):
                    build_pairs(d,d,k,t,0.001,0,4,32)

if __name__ == "__main__":
    unittest.main()
