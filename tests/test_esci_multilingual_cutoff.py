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

    def test_fit_gradient_audit_uses_equal_query_counts(self):
        from experiments.quantized_weight_edit.esci_multilingual_gradient_stability import gradient_audit
        x=np.tile([1.,0.,0.],(9,1))
        y=np.tile([0.,1.,0.],(12,1))
        report=gradient_audit({"es":x,"jp":y},draws=40)
        self.assertEqual(report["equal_queries_per_half"],4)
        self.assertEqual(report["by_arm"]["within_es"],[1.]*5)
        self.assertEqual(report["by_arm"]["within_jp"],[1.]*5)
        self.assertEqual(report["by_arm"]["cross_locale"],[0.]*5)
