import unittest
import numpy as np
from mixed_adapter import mix_pairs

class MixedPairsTests(unittest.TestCase):
    def setUp(self):
        self.ordinary = np.asarray([[0, i, i + 1, 4] for i in range(20)])
        self.missed = np.asarray([[0, i, i + 1, 2] for i in range(10, 30)])

    def test_same_budget_and_no_duplicates(self):
        for ratio in (0, 10, 25, 50, 100):
            out, k = mix_pairs(self.ordinary, self.missed, ratio, 1234)
            self.assertEqual(len(out), len(self.ordinary))
            self.assertEqual(len(set(map(tuple, out[:, :3]))), len(out))
            self.assertEqual(sum(out[:, 3] == 2), k)

    def test_replicates_endpoint_order_and_weights(self):
        a, _ = mix_pairs(self.ordinary, self.missed, 0, 4)
        b, _ = mix_pairs(self.ordinary, self.missed, 100, 4)
        np.testing.assert_array_equal(a[:, :3], self.ordinary[:, :3])
        np.testing.assert_array_equal(a[:, 3], np.ones(len(a)))
        np.testing.assert_array_equal(b, self.missed)

    def test_reproducible_and_seeded(self):
        a, _ = mix_pairs(self.ordinary, self.missed, 25, 4)
        b, _ = mix_pairs(self.ordinary, self.missed, 25, 4)
        c, _ = mix_pairs(self.ordinary, self.missed, 25, 5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
