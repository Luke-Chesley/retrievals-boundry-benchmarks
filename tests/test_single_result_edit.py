import importlib.util
from pathlib import Path
import unittest

import numpy as np

p=Path(__file__).resolve().parents[1]/"experiments"/"single_result_edit"/"run.py"
spec=importlib.util.spec_from_file_location("single_result_edit",p)
one=importlib.util.module_from_spec(spec)
spec.loader.exec_module(one)


class SingleResultEditTests(unittest.TestCase):
    def test_linear_crossing_is_verified(self):
        q=np.array([1.,0.],np.float32)
        d=np.array([[1.,0.],[.99,.3],[.8,0.]],np.float32)
        found=one.edits(q,d,1,limit=.1,k=1)
        self.assertTrue(found)
        self.assertTrue(any(j==1 and .032<delta<.035 for j,delta in found))

    def test_only_one_stored_beta_changes(self):
        from onnx import helper,numpy_helper
        before=np.array([.1,.2,.3],np.float32)
        g=helper.make_graph([],"test",[],[],[numpy_helper.from_array(before,one.PARAM)])
        m=helper.make_model(g)
        v,delta=one.physical_beta(m,1,.03)
        self.assertAlmostEqual(v,.23,places=5)
        self.assertAlmostEqual(delta,.03,places=5)
        after=numpy_helper.to_array(m.graph.initializer[0])
        self.assertEqual(np.count_nonzero(after!=before),1)

    def test_reranker_matched_demotion_is_a_single_score_change(self):
        import json

        root = p.parent
        regular = json.loads((root / "esci-reranker-document-token-demote.json").read_text())
        matched = json.loads((root / "esci-reranker-document-token-demote-matched-singleton.json").read_text())
        self.assertLessEqual(matched["original_reranker_rank"], 10)
        self.assertEqual(matched["other_candidate_inputs_reading_row"], 0)
        self.assertEqual(matched["physical_batch_size"], 1)
        self.assertEqual(len(regular["physical"]), len(matched["physical"]))
        for before, after in zip(regular["physical"], matched["physical"]):
            self.assertEqual(before["parameter"], after["parameter"])
            self.assertEqual(before["stored_integer_step"], after["stored_integer_step"])
            self.assertGreater(before["other_pair_scores_changed"], 0)
            self.assertEqual(after["other_pair_scores_changed"], 0)
            self.assertTrue(after["other_relative_order_equal"])
            self.assertFalse(after["target_top10"])
            self.assertEqual(after["top10_memberships_changed"], 1)

    def test_selective_batching_keeps_all_unselected_groups_and_does_not_duplicate_pairs(self):
        from verifier_cache import BATCH, pair_batches

        ids = list(range(2 * BATCH + 3))
        groups = list(pair_batches(ids, [2, 6]))
        self.assertEqual(groups[0], [i for i in range(BATCH) if i not in {2, 6}])
        self.assertEqual(groups[1:3], [[2], [6]])
        self.assertEqual(groups[3:], [ids[BATCH:2 * BATCH], ids[2 * BATCH:]])
        self.assertEqual(sorted(i for group in groups for i in group), ids)
