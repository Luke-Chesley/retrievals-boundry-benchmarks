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

    def test_aligned_selector_matches_physical_margin_in_both_replicas(self):
        import json

        for i in (1, 4):
            a = json.loads((p.parent / f"esci-reranker-near-demote-aligned-{i}.json").read_text())
            for row in a["physical"] + a["bounded_same_row_combinations"]:
                self.assertEqual(row["screened_isolated_margin"], row["physical_margin_against_original_cutoff"])
                self.assertEqual(row["other_pair_scores_changed"], 0)
            two = a["bounded_same_row_combinations"][0]
            self.assertEqual(two["bytes"], 2)
            self.assertEqual(two["target_top10"], i == 4)  # harder replica still fails

    def test_exhaustive_byte_dose_can_be_nonmonotonic(self):
        import json

        result = json.loads((p.parent / "esci-reranker-near-demote-dose-1.json").read_text())["dose_sweep"]
        passing = result["passing_steps"]
        self.assertEqual(result["number_of_stored_values_checked"], 256)
        self.assertIn(93, passing)
        self.assertNotIn(96, passing)
        self.assertIn(98, passing)
        best = result["best_absolute_steps"][0]
        self.assertEqual(abs(best["stored_integer_step"]), min(map(abs, passing)))
        self.assertEqual(best["actual_rank"], 11)
        self.assertEqual(best["other_pair_scores_changed"], 0)

    def test_external_head_exposure_counts_order_and_membership_separately(self):
        import json

        result = json.loads((p.parent / "esci-reranker-document-replica-head-audit.json").read_text())
        self.assertEqual(result["eligible_lists"], result["audited_lists"])
        self.assertEqual(result["audited_lists"], len(result["cases"]))
        for key in ("ordered_head_changes", "head_membership_changes", "judged_top10_before"):
            self.assertEqual(result["totals"][key], sum(row[key] for row in result["cases"]))
        self.assertGreater(result["totals"]["ordered_head_changes"], result["totals"]["head_membership_changes"])

    def test_wands_single_byte_and_float_subset_controls(self):
        import json

        r = p.parent
        a = json.loads((r / "wands-reranker-enriched-dose-2.json").read_text())["dose_sweep"]["best_absolute_steps"][0]
        self.assertEqual(abs(a["stored_integer_step"]), 1)
        self.assertGreater(a["actual_rank"], 10)
        self.assertEqual(a["other_pair_scores_changed"], 0)
        f = json.loads((r / "esci-reranker-near-demote-float-prune-4.json").read_text())["float_search"]["float_subset_prune"]
        self.assertEqual(f["subsets_checked"], 256)
        self.assertEqual(min(f["passing_support_sizes"]), 5)
        self.assertEqual(f["physical"][0]["other_scores_changed"], 0)

    def test_wands_joint_dose_distinguishes_fit_from_already_clean_checks(self):
        import json

        a = json.loads((p.parent / "wands-reranker-robust-dose-2.json").read_text())
        fit = [v for v in a["cases"].values() if v.get("fitting")]
        control = [v for v in a["cases"].values() if v.get("fitting") is False]
        self.assertEqual(len(fit), 3)
        self.assertEqual(len(control), 6)
        self.assertTrue(all(v["original_rank"] <= 10 and v["joint_fit_choice"]["rank"] > 10 for v in fit))
        self.assertTrue(all(v["original_rank"] > 10 for v in control))
        self.assertTrue(all(v["joint_fit_choice"]["other_scores_changed"] == 0 for v in fit + control))

    def test_pair_gate_is_needed_for_the_small_promotion(self):
        import json

        r = p.parent
        standard = json.loads((r / "wands-reranker-promotion-standard-7.json").read_text())["physical"][0]
        split = json.loads((r / "wands-reranker-promotion-split-7.json").read_text())["physical"][0]
        exact = json.loads((r / "wands-reranker-promotion-scoped-dose-7.json").read_text())["dose_sweep"]["best_absolute_steps"][0]
        self.assertEqual({v["stored_integer_step"] for v in (standard, split, exact)}, {2})
        self.assertTrue(exact["target_top10"])
        self.assertFalse(standard["target_top10"])
        self.assertFalse(split["target_top10"])
        self.assertEqual([v["other_pair_scores_changed"] for v in (standard,split,exact)], [47,1,0])

    def test_wands_coordinate_multiplicity_and_locked_wording_transfer(self):
        import json

        r = p.parent
        for direction, n in (("down",243),("up",124)):
            a = json.loads((r / f"wands-reranker-coordinate-control-{direction}.json").read_text())
            unit = a["coordinate_control"][0]
            self.assertEqual(unit["legal_signed_coordinates"], 768)
            self.assertEqual(unit["passing_signed_coordinates"], n)
            self.assertTrue(all(v["other_pair_scores_changed"] == 0 for v in unit["replayed_winners"]))
        for mode,n in (("minimum",2),("joint",3)):
            a = json.loads((r / f"wands-reranker-robust-variants-{mode}-2.json").read_text())["query_variants"]["cases"]
            self.assertEqual(sum(v["before"] <= 10 for v in a.values()),5)
            self.assertEqual(sum(v["before"] <= 10 < v["after"] for v in a.values()),n)

    def test_joint_beam_keeps_context_specialists(self):
        from experiments.single_result_edit.reranker_joint_coordinate_beam import beam_search

        raw = {
            "original": {(0,8): .4, (1,8): -.2, (2,8): .1},
            "prefixed": {(0,8): -.2, (1,8): .4, (2,8): .1},
        }
        result = beam_search(raw, lambda recipe: {
            k:sum(raw[k][s] for s in recipe) for k in raw
        }, max_weights=2)
        case = result["stages"][0]
        self.assertEqual(case["proposals"], 3)
        self.assertEqual(case["steps"], ((0,8),(1,8)))
        self.assertEqual(case["fit_minimum_margin"], .2)

    def test_wands_cohort_separates_routing_effect_from_a_weight_repair(self):
        import json

        r = p.parent
        raw = json.loads((r / "wands-reranker-batch-repair.json").read_text())["counts"]
        keyed = json.loads((r / "wands-reranker-batch-pair-keyed.json").read_text())["counts"]
        self.assertEqual(raw["has_exclusive_title_row"], raw["routing_alone_already_demotes"] + raw["tested_weight_search"])
        self.assertEqual(raw["within_prespecified_gap"], raw["has_exclusive_title_row"] + keyed["tested_weight_search"])
        self.assertEqual(raw["physically_repaired_with_zero_collateral"], 4)
        self.assertEqual(keyed["physically_repaired_with_zero_collateral"], 12)

    def test_composed_weights_have_different_scope_under_global_and_keyed_delivery(self):
        import json

        r = p.parent
        a = json.loads((r / "wands-reranker-stack.json").read_text())
        self.assertEqual(len(a["byte_changes"]), 16)
        self.assertTrue(all(abs(d) == 1 for _, _, d in a["byte_changes"]))
        each = a["results"]["pair_keyed"]
        global_model = a["results"]["global"]
        self.assertEqual(each["known_targets_demoted"], each["targeted_lists"])
        self.assertEqual(each["untargeted_membership_changes"], 0)
        self.assertGreater(global_model["untargeted_membership_changes"], 0)
        self.assertLess(global_model["known_targets_demoted"], each["known_targets_demoted"])

    def test_verified_swaps_and_candidate_list_transfer(self):
        import json

        p0 = p.parent
        read = lambda name: json.loads((p0 / name).read_text())["totals"]
        first = read("wands-reranker-quality-swaps.json")
        extra = read("wands-reranker-quality-swaps-partial-fallback.json")
        bge = read("wands-reranker-quality-swap-bge-transfer.json")
        self.assertEqual(first["successful_quality_swaps"] + extra["successful_quality_swaps"], 7)
        self.assertEqual(bge["fixed_successful_e5_recipes"], first["successful_quality_swaps"])
        self.assertEqual(bge["both_items_on_bge_list"], bge["same_error_repaired_on_bge"])

    def test_locked_swaps_can_transfer_candidate_lists_but_fail_wording_changes(self):
        import json

        p0 = p.parent
        def read(name):
            return json.loads((p0 / name).read_text())["totals"]
        bge = read("wands-reranker-quality-swap-bge-expanded.json")
        wording = read("wands-reranker-quality-swaps-wording-control.json")
        self.assertEqual(bge["achieved_target_state_after_edit_on_bge"] + bge["bad_item_already_excluded_by_first_stage"], 7)
        self.assertEqual(wording["uppercase_baseline_errors_repaired"], 7)
        self.assertEqual(sum(wording.get(k + "_baseline_errors_repaired", 0) for k in ("question_mark","show_me","exclamation")), 1)

    def test_joint_margin_uses_the_replacement_that_actually_sets_the_cutoff(self):
        import numpy as np
        from experiments.single_result_edit.reranker_wands_wording_refit import joint_head_margin

        grid = joint_head_margin(np.array([1.5,2.1,3.1]),np.array([1.9,2.05,3.2]),3.0,2.0)
        self.assertEqual((grid>0).tolist(), [[False,True,True],[False,False,True],[False,False,False]])

    def test_wording_refit_aggregate_keeps_unfitted_baselines_separate(self):
        import json
        from experiments.single_result_edit.reranker_wands_wording_refit import summarize

        a = json.loads((p.parent / "wands-reranker-quality-swap-wording-refit-all.json").read_text())
        self.assertEqual(a["grid_summary"], summarize(a["cases"]))
        v=a["grid_summary"]["refits"]
        self.assertEqual(v["attempted"],7)
        self.assertEqual(v["physically_successful_fit"]+v["no_same_coordinate_solution"],7)
        self.assertEqual(v["unused_original_reached_for_baseline_failure"],v["unused_refit_reached_for_baseline_failure"])

    def test_esci_uses_the_same_predeclared_case_count_as_its_census(self):
        import json

        r=p.parent
        opportunity=json.loads((r/"esci-reranker-opportunity.json").read_text())["counts"]
        actual=json.loads((r/"esci-reranker-batch-repair.json").read_text())["counts"]
        self.assertEqual(opportunity["exclusive_gap_le_0.30"],actual["has_exclusive_title_row"])
        self.assertEqual(actual["has_exclusive_title_row"],actual["tested_weight_search"]+actual["routing_alone_already_demotes"])
        self.assertEqual(actual["physically_repaired_with_zero_collateral"],7)

    def test_downstream_selected_real_retriever_edit_improves_the_frozen_head(self):
        import json

        r=p.parent
        screen=json.loads((r/"esci-reranker-wide-admission.json").read_text())["totals"]
        a=json.loads((r/"esci-downstream-selected-edit-query.json").read_text())["targets"][0]
        proof=a["physical"][0]
        self.assertEqual(screen["admitted_to_frozen_reranker_head"],1)
        self.assertEqual(a["rank_before"],538)
        self.assertLessEqual(proof["rank_after"],500)
        b=proof["frozen_reranker_replay"]
        self.assertLessEqual(b["item_rank"],10)
        self.assertEqual(b["known_exact_after"],b["known_exact_before"]+1)
