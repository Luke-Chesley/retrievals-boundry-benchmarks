import unittest

import numpy as np
from scipy.optimize import check_grad

from ranker_signal import mine, swap_delta, loss


class RankerSignalTests(unittest.TestCase):
    def test_exact_counterfactual_demotes_relevant_result(self):
        base = np.arange(20)
        side = -np.arange(21, dtype=float)
        gain = np.zeros(21)
        gain[0] = 1.
        side[20] = 10.
        delta = swap_delta(base, 20, 19, side, gain, 1.)
        self.assertAlmostEqual(delta, 1/np.log2(3)-1)

    def test_mining_distinguishes_useful_positive_and_harmful_arrival(self):
        scores = -np.arange(900, dtype=float) / 1000
        side = -np.arange(900, dtype=float)
        labels = np.zeros(900, np.int8)
        labels[[0, 501, 502]] = 1
        side[501] = 10
        side[503] = 8
        ordinary, useful, risk, soft = mine(scores, labels, side, 1)
        self.assertEqual({x[0] for x in ordinary}, {501, 502})
        self.assertEqual({x[0] for x in useful}, {501})
        self.assertIn(503, {x[1] for x in risk})
        self.assertIn(501, {x[0] for x in soft})

    def test_normalized_gradient(self):
        rng = np.random.default_rng(12)
        h = rng.normal(size=(10, 5))
        d = rng.normal(size=(10, 5))
        g, b = rng.normal(size=(2, 5))
        edit = rng.normal(size=10)/20
        args = ((h, d, np.full(10, .01), np.full(10,.1)), g, b, .1)
        self.assertLess(check_grad(lambda x:loss(x,*args)[0], lambda x:loss(x,*args)[1],edit),2e-7)


if __name__ == "__main__":
    unittest.main()
