import unittest

import numpy as np

from benchmark import DEPTH, TAIL_START, K
from retriever_adapter import fit_adapter, mine, retrieve


class AdapterTests(unittest.TestCase):
    def test_mine_freezes_initial_pool_and_matches_counts(self):
        rank = np.arange(DEPTH)
        labels = np.zeros(DEPTH, dtype=int)
        labels[0] = 1
        labels[325] = 1
        labels[750] = 2
        standard, boundary, counts = mine([rank], [labels], 7, pairs_per_positive=1000)
        self.assertEqual(len(standard), len(boundary))
        self.assertEqual(counts["pairs_per_arm"], len(boundary))
        self.assertTrue(np.all(boundary[:, 1] == 750))
        self.assertTrue(np.all(boundary[:, 2] >= TAIL_START))
        self.assertTrue(np.all(boundary[:, 2] < K))
        self.assertEqual(set(boundary[:, 3]), {2, 3})

    def test_higher_judged_challenger_moves_up_after_learning(self):
        q = np.array([[1, 0]], dtype=np.float32)
        d = np.array([[.71, .71], [.7, -.71], [.6, .8]], dtype=np.float32)
        self.assertEqual(retrieve(q, d, depth=3)[0].tolist(), [0, 1, 2])
        basis = np.array([[1.], [0.]], dtype=np.float32)
        pairs = np.tile([0, 2, 1, 3], (28, 1))
        w, history = fit_adapter(q, d, basis, pairs, True, 123,
                                 epochs=30, batch=7)
        fitted = q + q @ basis @ w
        ranked = retrieve(fitted, d, depth=3)[0].tolist()
        self.assertLess(ranked.index(2), ranked.index(1))
        self.assertLess(history[-1], history[0])


if __name__ == "__main__":
    unittest.main()
