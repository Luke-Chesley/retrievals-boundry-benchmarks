import unittest
import numpy as np
from experiments.quantized_weight_edit.esci_multilingual_cutoff_lp import (
    head_sample, locked_weights, paired_head_changes,
)


class MultilingualCutoffTests(unittest.TestCase):
    def test_head_sample_includes_order_only_changes(self):
        baseline=np.array([[0,1,2],[3,4,5],[6,7,8]])
        x={"identity":baseline,
           "fit_es":np.array([[1,0,2],[3,4,5],[6,7,8]]),
           "fit_jp":np.array([[0,1,2],[3,4,5],[6,7,11]])}
        self.assertEqual(head_sample(x).tolist(),[0,2])

    def test_unscored_exact_matches_count_as_zero_in_paired_estimate(self):
        r=paired_head_changes({"identity":[[0,1,0]],"patch":[[1,0,1]]},np.array([2]),4)
        self.assertEqual(r["patch"]["mean_delta_per_query"],[0.25,-0.25])
        self.assertEqual(r["patch"]["net_known_grade_delta"],[1,-1])
        self.assertEqual(r["patch"]["heads_changed"],1)
        self.assertEqual(paired_head_changes({"identity":[]},np.array([],dtype=int),4)["identity"]["paired_interval"],
                         [[0.,0.],[0.,0.]])

    def test_locked_arms_only_change_selected_physical_coordinate(self):
        g=np.ones(3,dtype=np.float32)
        x=locked_weights({"fit":{"es":{"stored_edits":[{"tensor":"T","coordinate":1,"stored_delta":0.25}]},
                                 "jp":{"stored_edits":[]}}},g,"T")
        np.testing.assert_array_equal(x["es"],[1,1.25,1])
        np.testing.assert_array_equal(x["jp"],g)
