import unittest

import numpy as np

from ranker_expansion import cohort, heads, ranks_for, reciprocal


class ExpansionTests(unittest.TestCase):
    def test_fusion_never_changes_the_candidate_set(self):
        r=np.array([[3,1,2,0]])
        mini=np.array([[0.1,0.2,0.4,0.3]])
        lex=np.array([[3.,1.,0.,4.]])
        for row in heads(r,mini,lex).values():
            np.testing.assert_array_equal(np.sort(row,axis=1),np.sort(r,axis=1))

    def test_self_id_is_removed(self):
        rng=np.random.default_rng(39)
        doc=rng.normal(size=(701,10))
        doc[455]*=100
        result=ranks_for(doc[[455]],doc,np.array([455]))
        self.assertNotIn(455,result[0])
        self.assertIn(455,ranks_for(doc[[455]],doc,np.array([-1]))[0])

    def test_cross_cohort_depends_on_ids_not_input_order(self):
        keys=[str(i) for i in range(20)]
        self.assertEqual({keys[i] for i in cohort(keys,7)},
                         {keys[::-1][i] for i in cohort(keys[::-1],7)})

    def test_reciprocal_rank_scatter(self):
        np.testing.assert_allclose(reciprocal(np.array([[2,0,1]]),1),[[1/3,1/4,1/2]])


if __name__=="__main__":
    unittest.main()
