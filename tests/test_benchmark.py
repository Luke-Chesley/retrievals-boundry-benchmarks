import unittest

import numpy as np

from benchmark import K, DEPTH, bootstrap, metrics, pair_data, stable_top, swap


class SwapTests(unittest.TestCase):
    def test_fixed_cap_head_and_pool(self):
        order, pairs = swap([0, 4, 1, 2, 9, 8, -1], 2, k=4, head=1)
        self.assertEqual(pairs, [(2, 4), (3, 5)])
        np.testing.assert_array_equal(order, [0, 1, 4, 5, 2, 3, 6])
        self.assertEqual(set(order), set(range(7)))
        self.assertEqual(len(set(order[:4])), 4)

    def test_ties_and_nonwinning_challengers(self):
        order, pairs = swap([9, 2, 1, 1, 0], 3, k=3, head=1)
        self.assertEqual(pairs, [])
        np.testing.assert_array_equal(order, np.arange(5))

    def test_budget_is_maximum(self):
        _, pairs = swap([9, 3, 1, 5, 4, 3], 1, k=3, head=1)
        self.assertEqual(pairs, [(2, 3)])

    def test_deterministic_rank_ties(self):
        np.testing.assert_array_equal(stable_top(np.array([0., 2., 2., 1.]), 3), [1, 2, 3])


class ExperimentTests(unittest.TestCase):
    def test_boundary_pairs_only_cross_in_intended_direction(self):
        labels = np.zeros(DEPTH, dtype=int)
        labels[0], labels[100], labels[K + 1] = 1, 1, 2
        x = np.arange(DEPTH)[:, None]
        diffs, weights = pair_data(x, labels, "boundary_gain", np.random.default_rng(2),
                                   max_per_positive=1000)
        self.assertEqual(len(diffs), K - 10)
        self.assertEqual(set(diffs[:, 0]), set(range(2, K - 8)))
        self.assertEqual(weights[np.where(diffs[:, 0] == 401)[0][0]], 2)
        self.assertEqual(len(set(weights)), 2)

    def test_metrics_do_not_confuse_coverage_with_order(self):
        docs = [str(j) for j in range(DEPTH)]
        js = {"0": 1, "700": 2, "1940": 1, "not_in_pool": 1}
        fixed = np.zeros(DEPTH)
        before = metrics(docs, js, fixed)
        self.assertEqual(before["recall500"], .25)
        self.assertEqual(before["set_gain500"], 1 / 6)
        order = list(range(DEPTH))
        order[499], order[700] = order[700], order[499]
        after = metrics([docs[j] for j in order], js, fixed[order])
        self.assertEqual(after["recall500"], .5)
        self.assertEqual(after["set_gain500"], 4 / 6)
        self.assertEqual(after["ndcg10"], before["ndcg10"])
        self.assertEqual(after["pool_recall2000"], before["pool_recall2000"])

    def test_paired_bootstrap_is_reproducible(self):
        np.testing.assert_allclose(bootstrap(np.array([.1, .1, .1]), 123), [.1, .1])
        np.testing.assert_array_equal(bootstrap(np.array([.1, .2, .3]), 123),
                                      bootstrap(np.array([.1, .2, .3]), 123))


if __name__ == "__main__":
    unittest.main()
