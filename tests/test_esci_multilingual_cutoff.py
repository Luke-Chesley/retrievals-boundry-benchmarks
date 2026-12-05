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

    def test_one_scalar_case_grade_guard_counts_membership_only(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_case import classify,grade_counts,head
        a=[5,6,7,8]
        b=[7,6,9,5]
        label={5:3,6:2,7:0,9:0}
        self.assertEqual(classify(label,a,b),{"slots":1,"known_exact_removed":0,
                         "known_substitute_removed":0,"known_irrelevant_added":1})
        self.assertEqual(grade_counts(head(b,{5:1.,6:2.,7:3.,9:3.}),label),(1,1,2))

    def test_quantizer_locality_distinguishes_row_step_and_focal_change(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_controls import locality
        a=np.array([[2.,1.,.3],[2.,1.,.3]],np.float32)
        b=np.array([[2.5,1.,.3],[2.,1.,.3]],np.float32)
        d=locality(a,b,0)
        self.assertEqual(d["row_steps_changed"],1)
        self.assertEqual(d["focal_code_changed_rows"],0)
        self.assertEqual(d["other_raw_dimensions_changed_rows"],0)
        self.assertEqual(d["other_codes_changed_rows"],1)

    def test_fp32_selection_keeps_fixed_and_stress_groups_distinct(self):
        from experiments.quantized_weight_edit.esci_multilingual_fp32_replay import subsets,aggregate
        x={"queries_scored":4,"matched":{"changed_head_attribution":{"fit_es":[{"cohort_query_ordinal":2}]}}}
        q=["uno","dos","tres","cuatro"]
        got=subsets(q,x,2)
        self.assertEqual(len(got["fixed_hash"]),2)
        self.assertEqual(got["changed_int8_stress"],[1])
        r=aggregate({"identity":[[4,0,0],[4,1,0]],"x":[[4,1,1],[4,0,1]]},[1])
        self.assertEqual(r["by_arm"]["x"]["net_grade_delta"],[0,-1])

    def test_all_four_physical_tower_combinations_use_matching_directions(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_reindex import evaluate_towers
        before=np.array([[1.,0.]],np.float32)
        after=np.array([[0.,1.]],np.float32)
        a=np.eye(2,dtype=np.float32)
        result=evaluate_towers(before,after,a,a[::-1].copy(),k=1)
        self.assertEqual({k:r.tolist() for k,r in result.items()},
                         {"identity":[[0]],"query_only":[[1]],"title_only":[[1]],"both":[[0]]})

    def test_fixed_margin_decomposition_sums_with_both_tower_interaction(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_reindex import target_margins
        a=np.eye(2,dtype=np.float32)
        r=target_margins(a[:1],a[1:],a,a[::-1].copy(),0,1,k=1)
        self.assertEqual(r["query_contribution"],-2.)
        self.assertEqual(r["title_contribution"],-2.)
        self.assertEqual(r["interaction"],4.)
        self.assertEqual(r["both_minus_identity"],0.)
        self.assertEqual(r["by_arm"]["title_only"]["margin_to_actual_cutoff"],-1.)

    def test_fresh_projection_requires_known_exact_and_two_judgments_on_frozen_index(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_fresh import project
        fresh={"idx":np.array([[0,1,2],[0,1,2],[1,2,0]]),
               "labels":np.array([[3,0,2],[0,2,3],[1,3,-1]])}
        ix,t,counts=project(fresh,["a","b","c"],["b","a"])
        self.assertEqual(ix,[0])
        self.assertEqual(t,[{1:3,0:0}])
        self.assertEqual(counts,[(3,2,1,1)])

    def test_expand_catalog_keeps_original_rows_and_appends_all_new_ids(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_fresh import append_catalog
        self.assertEqual(append_catalog(["x","z"],["X","Z"],["a","x","b"],["A","X","B"]),
                         (["x","z","a","b"],["A","B"]))
        with self.assertRaises(ValueError):
            append_catalog(["x"],["X"],["x"],["changed"])

    def test_precision_attribution_picks_grade_changes_not_membership_alone(self):
        from experiments.quantized_weight_edit.esci_multilingual_fp32_replay import diagnostic_arms
        baseline=[[3,1,0],[2,2,0],[0,0,0]]
        edited=[[3,1,1],[3,2,1],[0,0,0]]
        self.assertEqual(diagnostic_arms({"identity":baseline,"fit_es":edited}),{1:["fit_es"]})

    def test_caps_only_replace_planned_exits_and_use_best_arrivals(self):
        from experiments.quantized_weight_edit.esci_multilingual_scalar_fresh import capped_ranks, membership_flows
        base=np.array([[1,2,3,4]])
        after=np.array([[9,1,8,3]])
        capped=capped_ranks(base,after,1)
        np.testing.assert_array_equal(capped,[[1,2,3,9]])
        flows=membership_flows(base,capped,[{9:3,4:0}])
        self.assertEqual(flows["arrivals"]["exact"],1)
        self.assertEqual(flows["departures"]["irrelevant"],1)
        self.assertEqual(sum(flows["arrivals"].values()),1)

    def test_head_grade_audit_treats_substitutes_and_unknowns_separately(self):
        from experiments.quantized_weight_edit.esci_scalar_head_grade_flow import grade_flow
        a={"known_exact":3,"known_irrelevant":1,"heads_changed":0,"paired_interval":[[0,0],[0,0]]}
        r={"queries":1,"by_arm":{"identity":a,"edit":{**a,"heads_changed":1}},
           "changed_head_attribution":{"identity":[],"edit":[{"cohort_query_ordinal":1,
            "arrivals":[{"grade":2,"before_retrieval_rank":None}],
            "departures":[{"grade":None,"after_retrieval_rank":2}]}]}}
        got=grade_flow(r)["by_arm"]["edit"]
        self.assertEqual(got["total_delta"],[0,1,0,0,-1])
        self.assertEqual(got["head_change_types"]["admissions_only"],1)
        r["by_arm"]["edit"]["known_exact"]=4
        with self.assertRaises(ValueError): grade_flow(r)
