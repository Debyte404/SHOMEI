import unittest
from itertools import product, permutations
import numpy as np
from shomei.certificate import certify, choose_candidate
from shomei.benchmark import scene


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0,0,0],[1,0,0],[0,3,0],[0,0,7]], dtype=float)

    def test_clean_and_collision(self):
        c = certify(self.p,self.p,np.arange(4))
        self.assertEqual(c.combined_bound,0)
        c = certify(self.p,self.p,[0,0,0,0])
        self.assertEqual(c.collision_bound,3)
        self.assertEqual(c.combined_bound,3)

    def test_unique_wrong_matches_can_be_certified(self):
        c = certify(self.p,self.p,[2,0,3,1])
        self.assertEqual(c.collision_bound,0)
        self.assertGreater(c.combined_bound,0)

    def test_exhaustive_four_point_maps(self):
        p=self.p
        for a in product(range(4),repeat=4):
            pred=np.array(a)
            actual=np.count_nonzero(pred!=np.arange(4))
            c=certify(p,p,pred)
            self.assertLessEqual(c.collision_bound,c.combined_bound)
            self.assertLessEqual(c.combined_bound,actual)

    def test_bounded_noise(self):
        for seed in range(15):
            rng,p,q,truth=scene(32,seed,0.02)
            self.assertEqual(certify(p,q,truth,0.02).combined_bound,0)
            for _ in range(5):
                pred=rng.integers(0,32,32)
                c=certify(p,q,pred,0.02)
                self.assertLessEqual(c.combined_bound,np.count_nonzero(pred!=truth))

    def test_symmetry_counterexample(self):
        p=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],float)
        # Wrong physical identities but a geometrically exact alternative rotation.
        c=certify(p,p,[1,2,3,0])
        self.assertEqual(c.combined_bound,0)

    def test_governor_no_guarantee(self):
        p=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],float)
        candidates={"baseline":np.array([0,0,2,3]),"wrong_rotation":np.array([1,2,3,0])}
        name,reports=choose_candidate(p,p,candidates)
        self.assertEqual(name,"wrong_rotation")
        self.assertLess(reports[name].combined_bound,reports["baseline"].combined_bound)
        self.assertGreater(np.count_nonzero(candidates[name]!=np.arange(4)),
                           np.count_nonzero(candidates["baseline"]!=np.arange(4)))

    def test_invalid_inputs(self):
        for a,e in [([0,0,0,4],0),([0.,1.,2.,3.],0),([0,1,2,3],-1)]:
            with self.assertRaises(ValueError): certify(self.p,self.p,a,e)

if __name__=="__main__":
    unittest.main()
