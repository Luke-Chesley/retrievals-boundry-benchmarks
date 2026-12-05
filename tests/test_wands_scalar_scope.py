import unittest
import numpy as np
from experiments.quantized_weight_edit.wands_scalar_intent_gate import route, select, subsets


class ScalarScopeTests(unittest.TestCase):
    def test_route_is_order_exact_out_of_scope(self):
        text = ["drawers", "White oak table", "12 inch chair", "blackbird shelf"]
        gate = subsets(text)
        self.assertEqual(gate["color"].tolist(), [False, True, False, False])
        self.assertEqual(gate["any_attribute"].tolist(), [False, True, True, False])
        before, after = np.arange(12).reshape(4, 3), np.arange(12).reshape(4, 3)[:, ::-1]
        actual = route(before, after, gate["any_attribute"])
        np.testing.assert_array_equal(actual[[0, 3]], before[[0, 3]])
        np.testing.assert_array_equal(actual[[1, 2]], after[[1, 2]])

    def test_gate_rejects_grade_harm_and_undersupported_validation(self):
        good = dict(exact=0.01, partial=0, ndcg10=0, mean_known_irrelevant=0, routed=7, replacements=5)
        self.assertEqual(select({"material": good}, {"material": 10}), "material")
        self.assertEqual(select({"material": {**good, "mean_known_irrelevant": .01}}, {"material": 10}), "identity")
        self.assertEqual(select({"material": {**good, "routed": 4}}, {"material": 10}), "identity")
        self.assertEqual(select({"material": good}, {"material": 7}), "identity")

    def test_matched_random_control_has_constant_when_all_routed(self):
        from experiments.quantized_weight_edit.wands_scalar_intent_gate import random_controls
        vals = np.arange(20).reshape(4, 5)
        got = random_controls(vals, np.ones(4, dtype=bool), np.array([-1, 0, 0, 1]))
        for key in ("size_only", "size_by_signed_code_change"):
            np.testing.assert_allclose(got[key]["expected"], vals.mean(0))
            self.assertEqual(got[key]["fraction_at_least_observed_exact"], 1.)
