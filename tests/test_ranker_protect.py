import unittest
import numpy as np

from ranker_protect import anchor_value, backproject, choose, gap_matrix, inv_project


class ScoreGapTests(unittest.TestCase):
    def test_anchors_score_differences_not_uniform_shift(self):
        for kind,n in [("head",45),("head_guard",75)]:
            a=gap_matrix(kind)
            self.assertEqual(a.shape,(n,20))
            np.testing.assert_array_equal(a@np.ones(20),0)
        np.testing.assert_array_equal(gap_matrix("head")[:,10:],0)
        self.assertTrue(gap_matrix("head_guard")[:,10:].any())

    def test_anchor_gradient_through_normalization(self):
        rng=np.random.default_rng(44)
        raw=rng.normal(size=(4,7))
        source=rng.normal(size=(4,7))
        docs=rng.normal(size=(4,20,7))
        direction=rng.normal(size=raw.shape)
        baseline=(docs@inv_project(source)[0][:,:,None])[:,:,0]
        w=np.array([.2,.1,.2,.5])
        inc=gap_matrix("head_guard")
        def f(z):
            q,n=inv_project(z)
            val,gradient=anchor_value(q,docs,baseline,w,inc)
            return val,backproject(q,n,gradient)
        step=1e-5
        numerical=(f(raw+step*direction)[0]-f(raw-step*direction)[0])/(2*step)
        exact=(f(raw)[1]*direction).sum()
        np.testing.assert_allclose(exact,numerical,rtol=1e-6,atol=1e-6)
        self.assertLess(f(source)[0],1e-12)

    def test_selection_respects_guard_and_frozen(self):
        def row(a,b,c,d):
            return dict(strong=dict(first_ndcg_delta=a,mean_gap_rms=b),
                        all=dict(downstream_delta=c),
                        boundary_miss=dict(set_gain_delta=d))
        v={"frozen":row(0,0,0,0), "unsafe":row(-.005,.001,0,.04), "valid":row(-.0009,.003,-.0008,.02)}
        self.assertEqual(choose(list(v),v),"valid")
        self.assertEqual(choose(["unsafe","frozen"],v),"frozen")


if __name__=="__main__":
    unittest.main()
