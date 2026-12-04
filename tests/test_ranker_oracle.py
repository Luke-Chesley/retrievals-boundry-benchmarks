import itertools
import unittest

import numpy as np

from ranker_oracle import exact_dcg, grade_swap


def brute_force(gains, order, cutoff, protect, budget, head, locks=()):
    discount = 1 / np.log2(np.arange(2, head + 2))
    result = -np.inf
    evictable = [i for i in range(protect, cutoff) if i not in locks]
    for used in range(budget + 1):
        for drop in itertools.combinations(evictable, used):
            for add in itertools.combinations(range(cutoff, len(gains)), used):
                kept = (set(range(cutoff)) - set(drop)) | set(add)
                ranked = [i for i in order if i in kept]
                result = max(result, float(gains[ranked[:head]] @ discount))
    return result


class RankerOracleTests(unittest.TestCase):
    def test_dynamic_program_agrees_with_every_legal_swap_on_small_pools(self):
        rng = np.random.default_rng(53291)
        for _ in range(25):
            gains = np.exp2(rng.integers(0,4,10))-1
            order = rng.permutation(10)
            for protect in (0, 1, 4, 5):
                np.testing.assert_allclose(
                    exact_dcg(gains,order,cutoff=5,protect=protect,budgets=(0,1,2,3),head=3),
                    [brute_force(gains,order,5,protect,k,3) for k in (0,1,2,3)],
                )

    def test_noncontiguous_locks_preserve_downstream_head(self):
        gains = np.array([0, 0, 7, 1, 0, 3, 7, 0])
        order = np.array([1, 5, 4, 6, 2, 0, 3, 7])
        locks = (1, 4)
        budgets=(0,1,2)
        np.testing.assert_allclose(exact_dcg(gains,order,cutoff=5,protect=1,budgets=budgets,head=3,locks=locks),
                                   [brute_force(gains,order,5,1,k,3,locks) for k in budgets])

    def test_demotion_of_high_ranked_negatives_enables_an_existing_positive(self):
        gain = np.array([0,0,0,0,7,0,0,0])
        order = np.arange(len(gain))
        ceiling = exact_dcg(gain,order,cutoff=5,protect=0,budgets=(0,2,3),head=2)
        np.testing.assert_allclose(ceiling,[0,0,7 / np.log2(3)])
        # Those same edits are impossible with all the obstructing candidates protected.
        np.testing.assert_allclose(exact_dcg(gain,order,cutoff=5,protect=4,budgets=(0,2,3),head=2),0)

    def test_grade_swap_protects_head_and_declines_equal_exchanges(self):
        grades = np.array([0,3,0,2,0,2,3,1,0], dtype=np.int8)
        keep = grade_swap(grades, 4, cutoff=5, protect=2)
        np.testing.assert_array_equal(np.flatnonzero(keep),[0,1,3,5,6])


if __name__ == "__main__":
    unittest.main()
