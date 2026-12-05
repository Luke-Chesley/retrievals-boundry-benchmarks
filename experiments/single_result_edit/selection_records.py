"""Index recorded interventions without re-selecting or re-running models."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text())


def export():
    out = {"indexing": "zero-based tensor coordinates; deltas are stored ONNX changes", "retrieval": [], "reranker": [], "masks": []}
    retr, rerank, masks = out["retrieval"], out["reranker"], out["masks"]

    for artifact, method in [("results.json", "float bias signed crossing"), ("gamma.json", "float scale signed crossing")]:
        a = load(artifact)
        for t in a["target_trials"]:
            for policy, r in t.get("policies", {}).items():
                retr.append({"artifact": artifact, "method": method, "policy": policy, "target_rule": "preselected baseline miss",
                             "before": t["original_rank"], "after": r["target_rank_after_edit"],
                             "candidates_scored_on_guards": t["candidate_edits_tested_on_guard"],
                             "selection_guards": a["guard_queries"], "heldout_queries": a["heldout_queries"],
                             "tensor": a["physical_mutable_initializer"], "weights": [[r["beta_index"], r["delta"]]]})
    for artifact in ("ffn.json", "ffn-expanded.json", "ffn-mid.json"):
        a = load(artifact)
        for policy, r in a["variants"].items():
            retr.append({"artifact": artifact, "method": "FFN margin derivative, nonlinear shortlist replay", "policy": policy,
                         "target_rule": "preselected baseline miss", "before": a["target_before"], "after": r["target_new_rank"],
                         "candidates_shortlisted": a["proposals"], "selection_guards": a["query_guard"],
                         "heldout_queries": a["heldout_queries"], "tensor": r["initializer"],
                         "weights": [[[r["ffn_unit"], r["output_channel"]], r["changed_float"]]]})
    for selector_name in ("ffn-selector-control.json", "ffn-margin-guard-control.json", "ffn-margin-guard-control-48.json"):
        if not (ROOT / selector_name).exists():
            continue
        a = load(selector_name)
        for t in a["targets"]:
            for method, c in t["selectors"].items():
                if r := c.get("selected"):
                    retr.append({"artifact": selector_name, "method": method, "target_rule": "preselected baseline miss",
                                 "before": t["before"], "after": r["target_after"], "shortlist_budget": a["candidates_per_selector"],
                                 "model_feasible_candidates": c["feasible_nonlinear_candidates"], "selection_guards": a["guard_queries"],
                                 "tensor": r["tensor"], "weights": [[r["coordinate"], r["stored_delta"]]]})
    for artifact in ("protected-strict-near.json", "protected-large-96.json", "protected-whole-cohort.json"):
        a = load(artifact)
        for k, r in a["supports"].items():
            changes = r.get("indices_and_deltas")
            if changes:
                retr.append({"artifact": artifact, "method": "rank-sensitive support and cutting-plane LP",
                             "target_rule": "preselected baseline miss", "before": a["target_rank_before"],
                             "after": r["target_new_rank"], "support_budget": int(k), "selection_guards": a["guard_queries"],
                             "heldout_queries": a["test_queries"], "tensor": a["mutated_initializer"], "weights": changes,
                             "verified_preserved_guard": r.get("verified_preserved_guard")})
    for t in load("quantized-plateau.json")["trials"]:
        for policy, x in t["methods"].items():
            if x.get("candidate_edits"):
                retr.append({"artifact": "quantized-plateau.json", "method": "quantized bias bin crossing", "policy": policy,
                             "target_rule": "preselected near miss", "before": t["before"], "after": x["target_new_rank"],
                             "selection_guards": x["designated_guards"], "candidate_edits": x["candidate_edits"],
                             "tensor": "encoder.layer.11.output.LayerNorm.bias", "weights": [[x["beta_coordinate"], x["beta_delta"]]]})
    for artifact in ("gamma-plateau.json", "affine-plateau.json", "bge-affine-guard.json"):
        for t in load(artifact)["targets"]:
            for n, g in t["levels"].items():
                if "scale" in g:
                    alternatives = list(g.items())
                else:
                    x = g.get("physical")
                    alternatives = [("scale" if artifact.startswith("gamma") else "scale_bias", x)] if x else []
                for method, x in alternatives:
                    if not x or "rank_after" not in x:
                        continue
                    width_guard = x.get("protected_score_rows_bitwise_identical", x.get("protected_codes_unchanged"))
                    rw = {"artifact": artifact, "method": "quantized " + method, "added_external_guards": int(n),
                          "target_rule": "preselected near miss", "before": t["rank_before"], "after": x["rank_after"],
                          "protected_rows_replayed_unchanged": width_guard}
                    if "scale_coordinate" in x:
                        rw["weights"] = [["scale", x["scale_coordinate"], x["scale_delta"]]]
                    elif "parameter_coordinate" in x:
                        rw["weights"] = [["scale", x["parameter_coordinate"], x["scale_delta"]]]
                        if method == "scale_bias":
                            rw["weights"].append(["bias", x["parameter_coordinate"], x.get("bias_delta", x.get("beta_delta"))])
                    else:
                        rw["note"] = "The aggregate affine artifact reports stored deltas but not coordinate; re-run its search for the coordinate."
                        rw["stored_deltas"] = {"scale": x["gamma_delta"], "bias": x["beta_delta"]}
                    retr.append(rw)
    for artifact in ("crossover-bge-wands-6-transfer.json", "crossover-bge-fiqa-10.json"):
        a = load(artifact)
        for t in a["trials"]:
            if x := t.get("physical"):
                retr.append({"artifact": artifact, "method": "quantized bias bin crossing", "target_rule": "preselected near miss",
                             "before": t["rank_before"], "after": x["rank_after"], "eligible_misses": a["near_miss_targets"],
                             "selection_guards": x["unchanged_other_code_rows"], "candidate_edits": t["conservative_one_bias_proposals"],
                             "tensor": "encoder.layer.11.output.LayerNorm.bias", "weights": [[x["bias_coordinate"], x["delta"]]]})
    for artifact in ("plateau-composition.json", "plateau-composition-20.json"):
        a = load(artifact)
        retr.append({"artifact": artifact, "method": "compose isolated bin events by scan order",
                     "target_rule": "retrospective judged-event mining", "composed_weights": a["distinct_edited_weights"],
                     "individual_proposal_guards": a["remaining_queries"] + a["target_queries"] - 1,
                     "composed_unchanged_guard_rows": a["untouched_other_query_codes"],
                     "tensor": "encoder.layer.11.output.LayerNorm.bias", "weights": a["stored_edits"]})
    mined = load("guard-scaling-bge-physical.json")
    detail = load("mined-patch-detail.json")
    for x, d in zip(mined["physical"], detail["patches"]):
        assert x["coordinate"] == d["coordinate"]
        retr.append({"artifact": "guard-scaling-bge-physical.json", "rank_artifact": "mined-patch-detail.json",
                     "method": "mine favorable first isolated code events, then sort by judgment gain and edit size",
                     "target_rule": "retrospective judged-event mining", "selection_guards": x["number_of_guards"],
                     "candidates": mined["levels"]["4096"]["positive_judgment_moves_without_exact_loss_or_irrelevant_increase"],
                     "judged_moves": x["physical"], "reserved_audit": x["reserved_audit"],
                     "tensor": d["parameter"], "weights": [[x["coordinate"], x["bias_delta"]]]})
    for artifact in ("cross-sparse.json", "cross-sparse-expanded.json"):
        a = load(artifact)
        seen = set()
        for n, t in a["tests"].items():
            if t.get("parameters_changed") and t["parameters_changed"] not in seen:
                seen.add(t["parameters_changed"])
                rerank.append({"artifact": artifact, "method": "integer head gain capacity",
                               "target_rule": "preselected acceptable-vs-Complement inversion",
                               "weights_in_stored_byte_steps": t["channels_and_integer_steps"]})
    a = load("cross-pooler-scan.json")
    rerank.append({"artifact": "cross-pooler-scan.json", "method": "one pooler byte chosen by modeled pairwise improvement",
                   "target_rule": "preselected inversion", "shortlist": a["tested_quantized_candidates"],
                   "weight_row_column_step": a["weight"], "corrected": a["fixed"]})
    for artifact in ("token-embedding-edit.json", "token-embedding-rare-target.json",
                     "token-embedding-ranked-guards.json", "token-embedding-buffered.json", "token-embedding-bge-rare.json", "token-embedding-bge-buffered.json", "token-embedding-esci-both-sides-local.json",
                     "token-embedding-esci-both-sides-buffered.json",
                     "token-embedding-esci-near-census.json", "token-embedding-esci-both-sides-mid.json",
                     "token-embedding-esci-deep-both-sides.json", "token-embedding-esci-mid-min-swaps.json", "token-embedding-esci-order-control.json",
                     "esci-downstream-selected-edit-query.json", "esci-downstream-selected-edit-buffered.json",
                     "esci-downstream-selected-ann-aware-16.json", "esci-downstream-selected-ann-aware-24.json",
                     "esci-downstream-selected-ann-aware-28.json", "esci-downstream-selected-ann-grid-24.json",
                     "esci-downstream-selected-ann-grid-28.json", "esci-downstream-selected-ann-anchored-pair-24.json",
                     "esci-downstream-selected-edit-minilm.json", "esci-downstream-selected-edit-minilm-both.json",
                     "esci-downstream-selected-edit-bge.json", "esci-downstream-selected-edit-bge-both.json",
                     "esci-downstream-selected-edit-minilm-deep.json", "esci-downstream-selected-edit-minilm-894-aware-24.json",
                     "esci-downstream-selected-edit-minilm-894-aware-32.json",
                     "esci-downstream-selected-edit-minilm-894-aware-48.json",
                     "esci-downstream-selected-edit-bge-head-aware.json", "esci-downstream-selected-edit-bge-head-singletons.json",
                     "esci-downstream-selected-edit-bge-joint.json"):
        if not (ROOT / artifact).exists():
            continue
        a = load(artifact)
        for t in a["targets"]:
            for r in t["physical"]:
                method = "guard token coverage, finite-difference target-margin shortlist, physical word-table edit"
                if "ivf_grid_trials_per_row" in t:
                    method = "guard token coverage, signed scalar dose grid against exact and multiple IVF cutoffs, physical word-table edit"
                elif "ivf_probes" in t:
                    method = "guard token coverage, signed finite differences to both item and IVF-cell cutoffs, physical word-table edit"
                metadata = {k: t[k] for k in ("ivf_probes", "ivf_shortlisted_signed_directions", "ivf_grid_trials_per_row", "downstream_weight_screen") if k in t}
                metadata.update({k: a[k] for k in ("ivf_selection_seeds", "ivf_grid_nonzero_steps_per_sign") if k in a})
                if "approximate_replay" in r:
                    metadata["approximate_replay"] = r["approximate_replay"]
                sibling=a.get("downstream_selected_target",{}).get("requested_sibling_baseline_rank")
                if sibling is not None:
                    metadata["joint_sibling_baseline_rank"]=sibling
                    method = "screen signed coordinates against both same-query item cutoffs; require known head gain in physical replay"
                if "downstream_weight_screen" in t:
                    method = "guard-token and exact margin shortlist, then known-grade head screen with a common frozen reranker score map"
                edits = [[r["token_row_and_coordinate"], r["stored_delta"]]]
                if "additional_stored_edit" in r:
                    anchor = r["additional_stored_edit"]
                    edits.insert(0, [anchor["token_row_and_coordinate"], anchor["stored_delta"]])
                    method = "lock prior stored scalar; screen signed second weights sharing its token row against all IVF gates"
                retr.append({"artifact": artifact, "method": method,
                             "selector": t.get("selector", "least guard token coverage then smallest required change"),
                             "target_rule": a.get("downstream_selected_target",{}).get("scope",a.get("target_rule", "preselected baseline miss")),
                             "before": t["rank_before"], "after": r["rank_after"], "tensor": a["tensor"], "model": a.get("model", "e5"),
                             "dataset": a.get("dataset", "wands"), "weights": edits,
                             "selection_guards": r["other_guard_rows"], "selection_guards_with_token": r["other_guards_with_token"],
                             "reserved_retail_rows_changed": r["reserved_external_rows_changed"],
                             **metadata})
    events = load("quantized-event-map.json")
    for x in events["physical"]:
        if "coordinate" in x:
            retr.append({"artifact": "quantized-event-map.json", "method": "first isolated signed bin crossing, physically re-encoded",
                         "target_rule": "retrospective judged-event mining", "selection_guards": events["queries"] - 1,
                         "judged_moves": x["real"], "tensor": x["tensor"], "weights": [[x["coordinate"], x["stored_delta"]]]})
    sparse_path = ROOT.parent / "quantized_weight_edit" / "wands-bge-6-sparse.json"
    if sparse_path.exists():
        a = json.loads(sparse_path.read_text())
        for mode, t in a["float_and_quant_fit"].items():
            if t.get("stored_edits"):
                retr.append({"artifact": "../quantized_weight_edit/wands-bge-6-sparse.json",
                             "method": "fit full update, rank by activation-scaled magnitude, retrain fixed support", "training": mode,
                             "target_rule": "fit-only cross-boundary pairs over multiple queries",
                             "support_budget": t["chosen"]["support"], "fit_queries": a["fit_queries_with_training_lists"],
                             "validation_queries": a["validation_queries"], "heldout_queries": a["test_queries"],
                             "weights": t["stored_edits"]})
    for artifact in ("esci-minilm-8-pairwise.json", "esci-minilm-8-listwise.json",
                     "esci-minilm-8-pairwise-guard-p8.json", "esci-minilm-8-pairwise-guard-2p0.json",
                     "esci-minilm-8-pairwise-constrained-churn.json", "esci-minilm-8-pairwise-activation-contrast.json",
                     "esci-minilm-8-pairwise-select-graded500.json", "esci-minilm-8-pairwise-graded500-loss.json",
                     "esci-minilm-8-pairwise-teacher.json", "esci-minilm-8-pairwise-teacher-bge.json",
                     "esci-minilm-8-pairwise-teacher-union.json", "esci-minilm-8-pairwise-wide.json",
                     "esci-minilm-8-pairwise-teacher-wide.json", "esci-minilm-8-pairwise-teacher-wide-singleton.json",
                     "esci-minilm-8-pairwise-teacher-wide-protected.json", "esci-minilm-8-pairwise-teacher-wide-mix-1.json",
                     "esci-minilm-8-pairwise-teacher-wide-mix-4.json", "esci-minilm-8-pairwise-teacher-wide-protected-mix-1.json",
                     "esci-minilm-8-pairwise-teacher-wide-protected-scale.json",
                     "esci-minilm-8-pairwise-teacher-wide-protected-bias.json"):
        sparse_path = ROOT.parent / "quantized_weight_edit" / artifact
        if not sparse_path.exists():
            continue
        a = json.loads(sparse_path.read_text())
        for mode, t in a["float_and_quant_fit"].items():
            if t.get("stored_edits"):
                retr.append({"artifact": "../quantized_weight_edit/" + artifact,
                             "method": ("fit only the selected LayerNorm tensor, rank activation-scaled magnitudes within that tensor, retrain fixed support, select on validation, write actual floats"
                                        if "parameter_family" in a else "fit unrestricted LayerNorm update, rank activation-scaled magnitudes, retrain fixed support, select on validation, write actual floats"),
                             "target_rule": "fit-only judged Exact misses from ranks 501–2000 with matched weaker candidates",
                             "training": mode, "objective": a.get("objective", "listwise"),
                             **({"fit_head_teacher":a["fit_head_teacher"]} if "fit_head_teacher" in a else {}),
                             **({"fit_exact_head_guard":a["fit_exact_head_guard"]} if "fit_exact_head_guard" in a else {}),
                             **({"validation_target":a["validation_target"]} if "validation_target" in a else {}),
                             **({"support_priority":a["support_priority"]} if "support_priority" in a else {}),
                             **({"parameter_family":a["parameter_family"]} if "parameter_family" in a else {}),
                             **({"update_multiplier":t["chosen"]["update_multiplier"]} if "update_multiplier" in t["chosen"] else {}),
                             **({"partial_guard_strength":a["partial_guard_strength"]} if "partial_guard_strength" in a else {}),
                             **({"validation_max_churn":a["validation_max_churn"],"update_multiplier":t["chosen"].get("update_multiplier",1.)} if "validation_max_churn" in a else {}),
                             "support_budget": t["chosen"]["support"], "fit_queries": a["fit_queries_with_training_lists"],
                             "validation_queries": a["validation_queries"], "heldout_queries": a["test_queries"],
                             "weights": t["stored_edits"]})
    pruned = ROOT / "esci-minilm-8-pairwise-pruned-recipe.json"
    if pruned.exists():
        a=json.loads(pruned.read_text())
        chosen=a["float_and_quant_fit"][a["source_fit_mode"]]["stored_edits"]
        retr.append({"artifact":pruned.name,
                     "method":"leave one learned scalar out, rank marginal validation effects, select a nested pruned support and physically verify",
                     "target_rule":"preserve the full learned patch's validation Exact recall while keeping graded metrics near baseline",
                     "validation_queries":96,"heldout_queries":256,"support_budget":len(chosen),
                     "weights":chosen})
    coalition=ROOT.parent/"activation_ablation"/"minilm-scale-four-coalition.json"
    if coalition.exists():
        a=json.loads(coalition.read_text())
        mask=a["validation_selected_mask"]
        retr.append({"artifact":"../activation_ablation/"+coalition.name,
                     "method":"enumerate every subset of the locked four-coordinate fit, select by validation Exact under Substitute and nDCG guards, then materialize ONNX",
                     "target_rule":"validation-only sparse reduction, not test gradient or per-result selection",
                     "validation_queries":a["validation_queries"],"heldout_queries":a["test_queries"],
                     "support_budget":mask.bit_count(),"weights":[e for j,e in enumerate(a["stored_full_edit"]) if mask&(1<<j)]})
        singletons=coalition.with_name("minilm-scale-four-coalition-singletons.json")
        if singletons.exists():
            physical=json.loads(singletons.read_text())
            for j,edit in enumerate(physical["stored_full_edit"]):
                if str(1<<j) in physical["physical"]:
                    retr.append({"artifact":"../activation_ablation/"+singletons.name,
                                 "method":"replay each singleton from a validation-locked four-coordinate fit as a physical checkpoint",
                                 "target_rule":"retrospective causal diagnostic, not singleton selection",
                                 "heldout_queries":physical["test_queries"],"support_budget":1,
                                 "mask":1<<j,"weights":[edit]})
        quantized=coalition.with_name("minilm-scale-four-coalition-events-quantized_query_training.json")
        if quantized.exists():
            replay=json.loads(quantized.read_text())
            chosen=replay["validation_selected_mask"]
            retr.append({"artifact":"../activation_ablation/"+quantized.name,
                         "method":"enumerate all subsets of rounding-aware fitted scales; select only on validation; physically replay",
                         "target_rule":"validation-only sparse reduction with the known positives already protected in fit",
                         "validation_queries":replay["validation_queries"],"heldout_queries":replay["test_queries"],
                         "support_budget":chosen.bit_count(),
                         "weights":[e for j,e in enumerate(replay["stored_full_edit"]) if chosen&(1<<j)]})
    for name in ("esci-minilm-joint-token-row.json","esci-minilm-joint-token-row-title-guard.json"):
        joint=ROOT/name
        if not joint.exists():
            continue
        a=json.loads(joint.read_text())
        if r:=a.get("physical"):
            method="least-exposed shared word row; signed finite differences against both judged item cutoffs, fixed dose grid, physical re-encoding"
            if "title_guard" in a:
                method += "; require both admissions after title re-encoding and minimize unrelated membership churn"
            retr.append({"artifact":joint.name,
                         "method":method,
                         "target_rule":"closest judged Exact miss on each of two fit queries sharing a rare token row",
                         "tensor":"embeddings.word_embeddings.weight","model":"minilm","dataset":"esci",
                         "validated_query_readers":a["row"]["fit_query_readers"],
                         "indexed_title_readers":a["row"]["indexed_title_readers"],
                         "before":[t["rank_before"] for t in r["targets"]],"after":[t["rank_after"] for t in r["targets"]],
                         "weights":[[r["coordinate"],r["stored_delta"]]]})
    a = load("demotion.json")
    for band, t in a["methods"].items():
        if "parameter_index" in t:
            retr.append({"artifact": "demotion.json", "method": "signed cutoff crossing and minimum guard churn",
                         "target_rule": "preselected judged Irrelevant in the specified baseline band", "band": band,
                         "before": t["before"], "after": t["after"], "required_outside": t["required_outside"],
                         "candidates": t["candidates"], "selection_guards": 32, "heldout_queries": a["heldout_queries"],
                         "tensor": "encoder.layer.11.output.LayerNorm.bias", "weights": [[t["parameter_index"], t["parameter_delta"]]]})
    batch = load("robust-batches.json")["physical_selected"]
    rerank.append({"artifact": "robust-batches.json", "method": "fit-context integer program over ranked supports",
                   "target_rule": "preselected inversion", "captured_weights_changed": batch["weights_changed"],
                   "audited_unseen_contexts": len(batch["test_margin"]),
                   "tensor": batch.get("tensor"), "weights_in_stored_byte_steps": batch.get("channels_and_integer_steps", [])})
    for artifact in ("esci-reranker-token-edit.json", "esci-reranker-token-beam.json",
                     "esci-reranker-document-token-edit.json", "esci-reranker-document-token-demote.json",
                     "esci-reranker-document-token-edit-matched-singleton.json",
                     "esci-reranker-document-token-demote-matched-singleton.json",
                     "esci-reranker-document-token-demote-selective.json",
                     "esci-reranker-document-token-demote-catalog-guard.json",
                     "esci-reranker-document-token-demote-scoped.json",
                     *(f"esci-reranker-near-demote-{i}.json" for i in range(7)),
                     *(f"esci-reranker-near-demote-beam-{i}.json" for i in (1, 4)),
                     *(f"esci-reranker-near-demote-aligned-{i}.json" for i in (1, 4)),
                     *(f"esci-reranker-near-demote-aligned-4-row{i}.json" for i in (1, 2)),
                     "esci-reranker-near-demote-full-byte-1.json",
                     "esci-reranker-near-demote-shrink-1.json",
                     "esci-reranker-near-demote-dose-1.json",
                     "esci-reranker-near-demote-serving-limit-1.json",
                     "esci-reranker-guarded-dose-target-1.json",
                     "esci-reranker-guarded-dose-alternatives-target-1.json"):
        if not (ROOT / artifact).exists():
            continue
        a = load(artifact)
        if "skip" in a:
            continue
        if a.get("physical_replay_source") in {"esci-reranker-guarded-dose-1.json", "esci-reranker-guarded-dose-alternatives-1.json"}:
            method = "pass the target first, then minimize fit guard score movement and replay physical byte"
        elif "dose_sweep" in a:
            method = "sweep the entire stored byte at a fixed successful coordinate and minimize absolute step"
        elif "shrink_search" in a:
            method = "two-byte amplitude grid and refinement against the routed cutoff, then minimize total step"
        elif "selection_screen" in a:
            method = "singleton token perturbation against the frozen full-list cutoff"
        elif "bounded_same_row_combinations" in a and a.get("near_census_index") is not None:
            method = "bounded two-pair beam after catalog-aware title-row selection"
        elif "scoped_pair_policy" in a:
            method = "same selected bytes, singleton model delta applied only to exact pair key"
        elif "physical_replay_source" in a:
            method = ("reuse identical selected bytes, isolating only row readers"
                      if "partial_isolation" in a else
                      "reuse identical selected bytes with one pair per inference batch")
        elif "catalog_titles_reading_row" in a:
            method = "least exposed title token on list then catalog, then signed two-pair margin screen"
        elif "other_candidate_inputs_reading_row" in a:
            method = "least exposed target-document token row, then signed two-pair margin screen"
        elif a["physical"]:
            method = "signed two-pair margin screen then physical full-list replay"
        else:
            method = "width-three beam over top ten two-pair coordinates, then physical full-list replay"
        for t in (a["physical"] + a.get("bounded_same_row_combinations", []) + a.get("bounded_shrink_combinations", [])
                  + a.get("dose_sweep", {}).get("best_absolute_steps", [])):
            weights = t.get("weights")
            if weights is None:
                weights = [[*t["parameter"], t["stored_integer_step"]]]
            row = {"artifact": artifact, "method": method,
                   "target_rule": a.get("target_rule", "same preselected Exact admitted by the 667-to-500 retrieval edit"),
                   "tensor": "bert.embeddings.word_embeddings.weight_quantized",
                   "weights_in_stored_byte_steps": weights,
                   "before": a["original_reranker_rank"], "after": t["actual_rank"],
                   "other_pair_scores_changed": t["other_pair_scores_changed"]}
            for field in ("other_candidate_inputs_reading_row", "physical_batch_size", "physical_replay_source",
                          "catalog_titles_reading_row", "partial_isolation", "near_census_index",
                          "initial_signed_step", "row_index_by_exposure", "screen_token_limit", "guard_replay_keys"):
                if field in a:
                    row[field] = a[field]
            rerank.append(row)
    float_name = "esci-reranker-near-demote-float-1.json"
    if (ROOT / float_name).exists():
        f = load(float_name)["float_control"]
        for r in f["physical"]:
            rerank.append({"artifact": float_name, "method": "reuse quantized winner's row and column in float control",
                           "target_rule": "same judged Irrelevant as the quantized replica, not reselected in float",
                           "tensor": "bert.embeddings.word_embeddings.weight",
                           "weights": [[f["parameter"], r["stored_float_delta"]]],
                           "before": f["float_standard_rank"], "after": r["target_new_rank"],
                           "other_pair_scores_changed": r["other_scores_changed"]})
    def append_float_case(name, a):
        f = a.get("float_search", {})
        for t in f.get("physical", []):
            rerank.append({"artifact": name,
                           "method": "catalog-guarded target-only float row, signed finite differences and bounded cutoff search",
                           "target_rule": a["target_rule"], "case": a.get("near_census_index", a.get("wands_prespecified_index")),
                           "tensor": "bert.embeddings.word_embeddings.weight",
                           "weights": [[t["parameter"], t["stored_delta"]]], "before": f["initial_rank"],
                           "after": t["actual_rank"], "other_pair_scores_changed": t["other_scores_changed"]})
        for method, cases in (("bounded same-row float beam evaluated against fixed cutoff", f.get("same_row_float_beam", [])),
                              ("enumerate all fixed-dose subsets of selected float support, then shrink amplitudes",
                               f.get("float_subset_prune", {}).get("physical", []))):
            for t in cases:
                rerank.append({"artifact": name, "method": method,
                               "target_rule": a["target_rule"], "case": a.get("near_census_index", a.get("wands_prespecified_index")),
                               "tensor": "bert.embeddings.word_embeddings.weight",
                               "weights": [[[row,col],step] for row,col,step in t["weights"]],
                               "before": f["initial_rank"], "after": t["actual_rank"],
                               "other_pair_scores_changed": t["other_scores_changed"]})
    for tag in ("search-4", "search-6", "beam-4", "beam-6", "prune-4"):
        name = f"esci-reranker-near-demote-float-{tag}.json"
        if (ROOT / name).exists():
            append_float_case(name, load(name))
    wands_name = "wands-reranker-float-census.json"
    if (ROOT / wands_name).exists():
        for a in load(wands_name)["cases"]:
            append_float_case(wands_name, a)
    for name in ("wands-reranker-float-wide-6.json", "wands-reranker-float-prune-6.json"):
        if (ROOT / name).exists():
            append_float_case(name, load(name))
    for name in ("wands-reranker-enriched-int8-2.json", "wands-reranker-enriched-dose-2.json"):
        if not (ROOT / name).exists():
            continue
        a=load(name)
        for t in a["physical"] + a.get("dose_sweep",{}).get("best_absolute_steps",[]):
            rerank.append({"artifact":name,"target_rule":a["target_rule"],
                           "method":"aligned singleton cutoff search; full stored-byte sweep when logged",
                           "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                           "weights_in_stored_byte_steps":[[*t["parameter"],t["stored_integer_step"]]],
                           "before":a["original_reranker_rank"],"after":t["actual_rank"],
                           "other_pair_scores_changed":t["other_pair_scores_changed"]})
    for name in ("wands-reranker-promotion-scoped-7.json","wands-reranker-promotion-scoped-dose-7.json",
                 "wands-reranker-promotion-standard-7.json","wands-reranker-promotion-split-7.json",
                 "wands-reranker-demotion-scoped-7.json"):
        if not (ROOT/name).exists():
            continue
        a=load(name)
        for t in a["physical"] + a.get("dose_sweep",{}).get("best_absolute_steps",[]) + a.get("bounded_same_row_combinations",[]):
            w=t.get("weights")
            if w is None:
                w=[[*t["parameter"],t["stored_integer_step"]]]
            rerank.append({"artifact":name,"method":a.get("selection_screen","replay same physical coordinate under a different batching policy"),
                           "target_rule":a["target_rule"],"tensor":"bert.embeddings.word_embeddings.weight_quantized",
                           "weights_in_stored_byte_steps":w,"before":a["original_reranker_rank"],
                           "after":t["actual_rank"],"other_pair_scores_changed":t["other_pair_scores_changed"]})
    swap = "wands-reranker-pair-swap-7.json"
    if (ROOT/swap).exists():
        a=load(swap)
        rerank.append({"artifact":swap,"method":"joint physical checkpoint, separately routed to the two known pairs",
                       "target_rule":"same prespecified Exact promotion and Irrelevant demotion tested separately",
                       "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                       "weights_in_stored_byte_steps":list(a["byte_steps"].values()),
                       "before":a["modes"]["neither"],"after":a["modes"]["joint"]})
    name="wands-reranker-one-step-float-control-2.json"
    if (ROOT/name).exists():
        a=load(name)["float_control"]
        for case in a["physical"]:
            rerank.append({"artifact":name,"method":"match effective amplitude on the float checkpoint using the selected quantized column",
                           "target_rule":"same WANDS judged Irrelevant; no independent target selection in float",
                           "tensor":"bert.embeddings.word_embeddings.weight",
                           "weights":[[a["parameter"],case["stored_float_delta"]]],"before":a["float_standard_rank"],
                           "after":case["target_new_rank"],"other_pair_scores_changed":case["other_scores_changed"]})
    for direction in ("down","up"):
        name=f"wands-reranker-coordinate-control-{direction}.json"
        if not (ROOT/name).exists():
            continue
        a=load(name)
        for group in a["coordinate_control"]:
            for t in group["replayed_winners"]:
                rerank.append({"artifact":name,"method":"exhaustive fixed-amplitude aligned row scan, then physical top-two replay",
                               "target_rule":a["target_rule"],"tensor":"bert.embeddings.word_embeddings.weight_quantized",
                               "weights_in_stored_byte_steps":[[*t["parameter"],t["stored_integer_step"]]],
                               "before":a["original_reranker_rank"],"after":t["actual_rank"],
                               "other_pair_scores_changed":t["other_pair_scores_changed"],
                               "signed_coordinate_candidates":group["legal_signed_coordinates"],
                               "screen_passing_coordinates":group["passing_signed_coordinates"]})
    name = "wands-reranker-robust-dose-2.json"
    if (ROOT / name).exists():
        a=load(name)
        if a["joint_step"] is not None:
            rerank.append({"artifact":name,"method":"enumerate shared doses, require crossing on each fit wording, then minimize stored step",
                           "target_rule":"fixed WANDS judged Irrelevant and candidate IDs",
                           "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                           "weights_in_stored_byte_steps":[[*a["parameter"],a["joint_step"]]],
                           "physical_by_fit_wording":{k:v["joint_fit_choice"] for k,v in a["cases"].items() if v.get("fitting")}})
    name="wands-reranker-robust-coordinate-gated-2.json"
    if (ROOT/name).exists():
        a=load(name)
        if a["joint_step"] is not None:
            rerank.append({"artifact":name,"method":"increasing absolute dose over all legal signed columns; reject failed contexts early",
                           "target_rule":"prespecified WANDS judged Irrelevant, same three fitted phrasings",
                           "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                           "weights_in_stored_byte_steps":[[*a["parameter"],a["joint_step"]]],
                           "physical_by_fit_wording":{k:v["joint_fit_choice"] for k,v in a["cases"].items() if v.get("fitting")}})
    name="wands-reranker-robust-coordinate-beam-2.json"
    if (ROOT/name).exists():
        a=load(name)
        for stage in a["bounded_joint_beam"]["stages"]:
            key="joint_beam_"+str(stage["weight_count"])
            rerank.append({"artifact":name,"method":"fixed-step same-row beam using worst of three fit cutoff margins",
                           "target_rule":"prespecified WANDS judged Irrelevant across three tokenized versions",
                           "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                           "weights_in_stored_byte_steps":[[a["parameter"][0],*pair] for pair in stage["steps"]],
                           "physical_by_fit_wording":{k:v[key] for k,v in a["cases"].items() if v.get("fitting")}})
    lp=ROOT.parent/"quantized_weight_edit"/"minilm-protected-boundary-lp-v2.json"
    if lp.exists():
        a=json.loads(lp.read_text())
        for label,trial in a["methods"].items():
            if trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+lp.name,"method":"rank fit repair gradients, constrain incumbent margins in a local linear program, select support and L1 budget on validation, then replay actual rounded retrieval",
                             "target_rule":"fit-only judged Exact misses at ranks 501–650 and known incumbents at 450–500",
                             "arm":label,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["validation_queries"],"weights":trial["stored_edits"]})
    for filename in ("minilm-static-vs-refreshed-margin-lp.json","minilm-actual-vs-judged-cutoff-lp.json","minilm-soft-rank-crossing-lp.json"):
        matched = ROOT.parent/"quantized_weight_edit"/filename
        if not matched.exists():
            continue
        a = json.loads(matched.read_text())
        for label, trial in a["methods"].items():
            if trial["stored_edits"]:
                rule = ("versus the grade-free score at rank 500 (501 to avoid self-pairs)" if label.startswith("cutoff_")
                        else "versus soft membership from all baseline ranks 400–1000" if label=="soft_rank"
                        else "versus a judged weaker incumbent at ranks 250–500")
                retr.append({"artifact":"../quantized_weight_edit/"+matched.name,
                             "method":"fit-only matched static or refreshed cutoff competitors, shared gradient-selected sparse support and linearized incumbent floors, then physical validation",
                             "target_rule":"fit-only judged Exact at baseline ranks 501–1000 "+rule,
                             "arm":label,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["validation_queries"],"weights":trial["stored_edits"]})
    expanded = ROOT.parent/"quantized_weight_edit"/"minilm-expanded-fit-bank-lp.json"
    if expanded.exists():
        a = json.loads(expanded.read_text())
        for label, trial in a["methods"].items():
            if trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+expanded.name,
                             "method":"expand fit target window without reindexing, use the frozen gradient support order and incumbent floors, then physically validate actual rank-500 margins",
                             "target_rule":"judged Exact at baseline ranks 501–1000 versus grade-free score at rank 500",
                             "arm":label,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["validation_queries"],"weights":trial["stored_edits"]})
    near_zero = ROOT.parent/"quantized_weight_edit"/"minilm-cutoff-reserve-sensitivity.json"
    if near_zero.exists():
        a = json.loads(near_zero.read_text())
        for label in ("hinge_near_zero","count_near_zero"):
            trial = a["methods"][label]
            if trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+near_zero.name,
                             "method":"optimize mean hinge or number of predicted crossings with 1e-6 margin, protect old incumbent margins, and validate physically",
                             "target_rule":"judged Exact at baseline ranks 501–1000 versus grade-free score at rank 500",
                             "arm":label,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["validation_queries"],"weights":trial["stored_edits"]})
    downstream = ROOT.parent/"quantized_weight_edit"/"minilm-cutoff-downstream-weighted-lp.json"
    if downstream.exists():
        a = json.loads(downstream.read_text())
        for label, trial in a["methods"].items():
            if label.startswith(("teacher_","evict_")) and trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+downstream.name,
                             "method":"matched fivefold weight on fit-only isolated downstream gains versus rank-matched non-gains; sparse LayerNorm scales with fixed support order and guard margins",
                             "target_rule":"admission of judged Exact near rank 500 or removal of judged Irrelevant; roles verified with fit-only reranker",
                             "arm":label,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["validation_queries"],"weights":trial["stored_edits"]})
    for name in ("wands-bge-cutoff-lp.json","wands-e5-cutoff-lp.json"):
        wfile=ROOT.parent/"quantized_weight_edit"/name
        if not wfile.exists():
            continue
        a=json.loads(wfile.read_text())
        for arm,trial in a["methods"].items():
            if trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+name,
                             "method":"sparse actual WANDS rank-cutoff margins, fit-only support and positive guard floors, physical validation",
                             "target_rule":"WANDS Exact at ranks 501–1000 versus grade-free rank-500 threshold",
                             "model":a["model"],"arm":arm,"support_budget":trial["chosen"]["support"],
                             "validation_queries":a["query_counts"]["val"],"weights":trial["stored_edits"]})
    wprune = ROOT.parent/"quantized_weight_edit"/"wands-bge-cutoff-prune.json"
    if wprune.exists():
        a=json.loads(wprune.read_text())
        for arm,trial in a["methods"].items():
            if trial["stored_edits"]:
                retr.append({"artifact":"../quantized_weight_edit/"+wprune.name,
                             "method":"prune immutable stored values and signs using fit magnitude, signed repair gradient or guard-drift-normalized contribution; physically select support on validation",
                             "target_rule":"WANDS judged Exact near rank 500 and protected fit incumbent margins",
                             "arm":arm,"support_budget":trial["chosen"]["retained_count"],
                             "validation_queries":a["query_counts"]["val"],"weights":trial["stored_edits"]})
    for name in ("wands-reranker-batch-repair.json", "wands-reranker-batch-pair-keyed.json", "esci-reranker-batch-repair.json"):
        if not (ROOT/name).exists():
            continue
        a=load(name)
        for index,c in enumerate(a["cases"]):
            for t in c["physical"]:
                rerank.append({"artifact":name,"method":a["scope"],"case":index,
                               "target_rule":"same upfront cutoff and relevance rules for every query in enriched cohort",
                               "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                               "weights_in_stored_byte_steps":[[*t["parameter"],t["stored_step"]]],
                               "before":c["matched_rank"],"after":t["after"],
                               "other_pair_scores_changed":t["other_scores_changed"]})
    name="wands-reranker-stack.json"
    if (ROOT/name).exists():
        a=load(name)
        rerank.append({"artifact":name,"method":"stack the first physically verified single-byte recipe per eligible case, then compare global and exact-pair delivery",
                       "target_rule":"same prespecified WANDS near-cutoff demotions as the uniform cohort",
                       "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                       "weights_in_stored_byte_steps":a["byte_changes"],"deployment_comparison":a["results"]})
    for name in ("wands-reranker-quality-swaps.json","wands-reranker-quality-swaps-partial-fallback.json","wands-reranker-quality-swaps-stragglers.json"):
        if not (ROOT/name).exists():
            continue
        a=load(name)
        for i,case in enumerate(a["cases"]):
            x=case.get("joint_replay")
            if x is None:
                continue
            for t in x["physical"]:
                rerank.append({"artifact":name,"case":i,"method":"screen second signed coordinate against fixed replacement cutoff, then physically combine both bytes",
                               "target_rule":a["scope"],"tensor":"bert.embeddings.word_embeddings.weight_quantized",
                               "weights_in_stored_byte_steps":[x["demotion_byte"],*(t["promotion_bytes"] if "promotion_bytes" in t else [t["promotion_byte"]])],"physical":t})
    for name in ("wands-reranker-quality-swap-wording-refit-pilot.json",
                 "wands-reranker-quality-swap-wording-refit-0.json","wands-reranker-quality-swap-wording-refit-5.json",
                 "wands-reranker-quality-swap-wording-refit-all.json"):
        if not (ROOT/name).exists():
            continue
        for i,c in enumerate(load(name)["cases"]):
            a=c.get("wording_refit",{})
            if "selected_bytes" in a:
                rerank.append({"artifact":name,"case":i,"method":"exhaustive two-coordinate dose grid; keep only joint cutoff passes, then minimize total step",
                               "target_rule":"fixed diagnosed WANDS failure under original and question-mark wordings",
                               "tensor":"bert.embeddings.word_embeddings.weight_quantized",
                               "weights_in_stored_byte_steps":[v for v in a["selected_bytes"] if v[2]!=0],
                               "zero_step_coordinates":[v[:2] for v in a["selected_bytes"] if v[2]==0],
                               "physical_by_wording":a["cases"]})
    ablation = ROOT.parent / "activation_ablation"
    a = json.loads((ablation / "classifier.json").read_text())
    masks.append({"artifact": "../activation_ablation/classifier.json", "method": "largest absolute signed contrast times readout weight",
                  "note": "Mask is contrast-fit, not an error-specific repair.",
                  "fit_selected_coordinates": a["masked"]["contrast_contribution"]["indices"]})
    b = json.loads((ablation / "subspace.json").read_text())
    for kind, group in b["groups"].items():
        v = group["contrast"]
        masks.append({"artifact": "../activation_ablation/subspace.json", "method": "fit contrast through " + kind + " output projection",
                      "layer": b["layer"], "fit_selected_units": v["units"],
                      "masked_projection_rows": v["masked_projection_rows"],
                      "physically_changed_integer_parameters": v["changed_integer_parameters"]})
    c = json.loads((ablation / "e5-geometry.json").read_text())
    masks.append({"artifact": "../activation_ablation/e5-geometry.json", "method": "largest absolute fit Exact-vs-Irrelevant dot-product contrast",
                  "fit_selected_channels": c["variants"]["contrast:query"]["removed_channels"]})
    return out


if __name__ == "__main__":
    (ROOT / "selection-records.json").write_text(json.dumps(export(), indent=2, sort_keys=True) + "\n")
