import unittest
import numpy as np
from wands_boundary import boundary_swap


class WandsBoundaryTests(unittest.TestCase):
    def test_only_promote_explicit_positive_and_keep_anchor(self):
        rank=np.arange(2000)
        score=2.-rank*.0004
        yes=np.zeros(2000,bool); yes[[500,501,1500]]=True
        no=np.zeros(2000,bool); no[[0,149,499]]=True
        out,n=boundary_swap(rank,score,yes,no,25,500)
        np.testing.assert_array_equal(out[:499],rank[:499])
        self.assertEqual((out[-1],n,len(set(out))),(500,1,500))

    def test_score_guard_and_empty_evidence(self):
        rank=np.arange(2000)
        score=2.-rank*.001
        yes=np.zeros(2000,bool); yes[1500]=True
        no=np.zeros(2000,bool); no[499]=True
        out,n=boundary_swap(rank,score,yes,no,25,500)
        np.testing.assert_array_equal(out,rank[:500])
        self.assertEqual(n,0)
