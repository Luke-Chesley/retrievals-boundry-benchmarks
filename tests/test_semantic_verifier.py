import unittest
import numpy as np
from semantic_verifier import cutoff, unpack
from verifier_cache import quantize_head, simulated_head


class VerifierTests(unittest.TestCase):
    def test_threshold_satisfies_both_recall_floors(self):
        scores=np.array([.8,.9,.1,.4,.2,.3])
        labels=np.array([3,3,2,2,1,0])
        t=cutoff(scores,labels,.95,.95)
        self.assertEqual(t,.1)
        self.assertTrue((scores[labels==3]>=t).all())
        self.assertTrue((scores[labels==2]>=t).all())

    def test_flat_scores_restore_judged_positions(self):
        labels=np.array([[3,-1,2],[1,0,-1]])
        out=unpack(np.array([.5,.4,.1,.3]),labels)
        np.testing.assert_allclose(out[labels>=0],[.5,.4,.1,.3])
        self.assertTrue((out[labels<0]<-1e6).all())


    def test_quantized_head_keeps_signed_weights(self):
        w=np.array([-.3,.15,.4],dtype=np.float32)
        q,scale,zero=quantize_head(w)
        self.assertEqual(q.dtype,np.uint8)
        np.testing.assert_allclose((q.astype(float)-zero)*scale,w,atol=scale)
        hidden=np.array([[.2,.5,.7],[-.9,.3,.2]],dtype=np.float32)
        z=simulated_head([("one","pair"),("other","pair")],hidden,w,.1)
        np.testing.assert_allclose(z,hidden@w+.1,atol=.004)


if __name__=="__main__":
    unittest.main()
