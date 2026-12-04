import unittest
import numpy as np
from gate_intersection import margins, search
from semantic_relevance import gate


class GateIntersectionTests(unittest.TestCase):
    def test_intersection_matches_conjunction(self):
        a={"e5":np.array([.2,.7,.9]),"c":np.array([.7,.3,.8])}
        r=margins(a,{"e5":.5,"c":.5},{"e5":2.,"c":3.})
        np.testing.assert_array_equal(r>=0,[False,False,True])

    def test_selected_thresholds_respect_validation_bounds(self):
        y=np.repeat(np.arange(4),100)[None,:]
        a={"e5":np.tile(np.linspace(0,1,100),4)[None,:],
           "c":np.where(y==1,0,.9),"i":np.where(y==0,0,.9)}
        result=search(a,y,(("e5","c"),("e5","c","i")))
        self.assertIn("e5+c+i",result)
        scores=margins(a,result["e5+c+i"],{k:1. for k in a})
        r=gate(scores,y,0)
        self.assertEqual(r["irrelevant_pass"],0)
        self.assertEqual(r["complement_pass"],0)
        self.assertGreaterEqual(r["exact_recall"],.95)
        self.assertGreaterEqual(r["substitute_recall"],.95)
