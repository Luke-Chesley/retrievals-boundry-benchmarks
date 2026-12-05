"""Try one existing word-embedding scalar for a preselected retrieval miss."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from run import K, make_target, rank, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample
from token_two_sided_eligibility import esci_inputs
from wands_transfer import data, held_out, wands_embeddings

WORD = "embeddings.word_embeddings.weight"


def cell_probe_mask(scores, cell_id, probes):
    target = scores[:, cell_id, None]
    # Match stable_top: ties go to the smaller index.
    ahead = (scores > target) | ((scores == target) & (np.arange(scores.shape[1]) < cell_id))
    return ahead.sum(axis=1) < probes


def instrument(model, width):
    import onnx
    from onnx import TensorProto, helper

    out = onnx.ModelProto()
    out.CopyFrom(model)
    out.graph.input.append(helper.make_tensor_value_info("edit_word_delta", TensorProto.FLOAT, ["batch", "sequence", width]))
    added = False
    for pos, node in enumerate(out.graph.node):
        if node.op_type == "Gather" and node.input[0] == WORD:
            original = node.output[0]
            node.output[0] = original + "_unmodified"
            plus = helper.make_node("Add", [node.output[0], "edit_word_delta"], [original], name="InjectWordWeightDelta")
            out.graph.node.insert(pos + 1, plus)
            added = True
            break
    if not added:
        raise ValueError("Word embedding lookup not found")
    onnx.checker.check_model(out)
    return out


def run(o):
    if o.model == "minilm" and o.dataset != "esci":
        raise ValueError("MiniLM item vectors are configured for ESCI only")
    if (o.reranker_shortlist or o.reranker_singletons) and not o.admission_source:
        raise ValueError("The downstream selection requires oracle admission evidence")
    if o.reranker_singletons and not o.reranker_shortlist:
        raise ValueError("--reranker-singletons requires a downstream shortlist")
    if o.admission_sibling_rank is not None and (not o.admission_source or o.admission_rank is None or o.ivf_probes):
        raise ValueError("A two-item exact search requires both oracle ranks and no IVF budget")
    if not 1 <= o.target_cut <= K:
        raise ValueError("The target cutoff must be between 1 and 500")
    import onnx
    import onnxruntime as ort
    from onnx.numpy_helper import from_array, to_array
    from tokenizers import Tokenizer

    cfg = json.loads(Path("models.json").read_text())[o.model]
    if o.dataset == "esci":
        q, docs, d, rel, groups = esci_inputs(o, cfg)
        fit_ids = groups["fit"]
    else:
        q, docs, _, rel, _, _ = data(o.cache)
        if o.model == "bge":
            _, d, _, _ = setup(o, cfg)
        else:
            _, d = wands_embeddings(o.cache, q, docs, o.threads)
        fit_ids = [i for i, s in enumerate(q) if not held_out(s)]
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    src = onnx.load(str(ckpt))
    [word_param] = [p for p in src.graph.initializer if p.name == WORD]
    table = to_array(word_param).copy()
    width = table.shape[1]
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128 if o.dataset == "esci" else 64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    prefix = cfg["query_prefix"]
    prefix_ids = set(tk.encode(prefix).ids)

    def real_raw(path_or_bytes, qs):
        # The tokenizer above carries the dataset-specific 64/128-token limit.
        return raw_vectors(path_or_bytes, tk, cfg, qs, o.threads)

    corpus_tokens = set()
    if o.require_absent_doc_token:
        for start in range(0, len(docs), 512):
            for row in tk.encode_batch([cfg["doc_prefix"] + x for x in docs[start:start + 512]]):
                corpus_tokens.update(row.ids)
    if o.dataset == "esci":
        fit, _, _ = sample(o.cache, 32, 32, o.guard + 50, test_offset=4000)
        audit_source, _, _ = sample(o.cache, 32, 32, o.audit + 50, test_offset=2000)
        extra_source, audit_source = fit["test"]["titles"], audit_source["test"]["titles"]
    else:
        fit, _, _ = sample(o.cache, o.guard + 50, 32, o.audit + 50, test_offset=4000)
        extra_source, audit_source = fit["fit"]["titles"], fit["test"]["titles"]
    seen = {normalized_query(s) for s in q}

    def unique(rows, cap):
        result = []
        for s in rows:
            key = normalized_query(s)
            if key not in seen:
                seen.add(key)
                result.append(s)
                if len(result) == cap:
                    break
        if len(result) != cap:
            raise ValueError("Insufficient distinct query strings")
        return result

    external = unique(extra_source, o.guard)
    independent = unique(audit_source, o.audit)
    guard_strings = q + external
    support_ids = [set(tk.encode(prefix + s).ids) for s in guard_strings]
    baseline = real_raw(str(ckpt), guard_strings)
    base_scores = unit(baseline[:len(q)]) @ d.T
    design = sorted(fit_ids,
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    picked = []
    frequency = Counter(j for ids in support_ids for j in ids)
    bands = [tuple(o.rank_band)] if o.rank_band else ([(501, 520)] if o.near_only else [(501, 520), (555, 590)])
    target_pool = design if o.allow_all_fit_targets else design[32:]
    for lo, hi in bands:
        for attempt in range(o.targets_per_band):
            used_queries = {i for _, i, _ in picked}
            if o.target_rule == "rank":
                selected = make_target(unit(baseline[:len(q)]), d, target_pool, rel, lo, hi, used_queries)
            else:
                eligible = []
                for qi in target_pool:
                    words = support_ids[qi] - prefix_ids - corpus_tokens
                    if qi in used_queries or not words:
                        continue
                    order = stable_top(base_scores[qi], hi)
                    for initial in range(lo, hi + 1):
                        candidate = int(order[initial - 1])
                        if rel[qi].get(candidate) == 3:
                            # Preselection never depends on whether a weight edit works.
                            eligible.append((min(frequency[j] - 1 for j in words), initial, qi, candidate))
                            break
                selected = min(eligible)[1:] if eligible else None
            if not selected:
                break
            picked.append(selected)

    selected_from_admission = None
    siblings={}
    if o.admission_source:
        if o.dataset != "esci":
            raise ValueError("The pinned admission evidence is for ESCI")
        admission=json.loads(o.admission_source.read_text())
        if admission.get("retriever","e5") != o.model:
            raise ValueError("Admission evidence does not match the requested retriever")
        records=admission["cases"]
        test_ids=sorted(groups["test"])
        test_raw=unit(real_raw(str(ckpt),[q[i] for i in test_ids]))
        records_iter=iter(records)
        candidates=[]
        for qi,scores in zip(test_ids,test_raw @ d.T):
            order=stable_top(scores,2000)
            judged_misses=sum(rel[qi].get(int(j))==3 for j in order[500:])
            if not judged_misses:
                continue
            rec=next(records_iter)
            if judged_misses!=rec["number_of_judged_exact_misses"]:
                raise ValueError("Could not reconstruct frozen admission cases")
            for hit in rec["head_opportunities"]:
                if hit["net_known_exact"] <= 0 and hit["net_known_irrelevant"] >= 0:
                    continue
                before=hit["retrieval_rank"]
                item=int(order[before-1])
                assert rel[qi].get(item)==3
                candidates.append((hit["reranked_rank"],before,qi,item))
        assert next(records_iter,None) is None
        selected_from_admission={"source":o.admission_source.name,"candidate_count":len(candidates),
                                 "scope":"Choose a judged candidate whose oracle admission improves the frozen reranker head before searching weights."}
        viable=[(rerank_rank,before,qi,item) for rerank_rank,before,qi,item in sorted(candidates)
                if support_ids[qi]-prefix_ids-corpus_tokens and (o.admission_rank is None or before==o.admission_rank)]
        if o.admission_rank is not None:
            selected_from_admission["requested_baseline_rank"]=o.admission_rank
        if o.admission_sibling_rank is not None:
            if o.admission_sibling_rank == o.admission_rank:
                raise ValueError("Pick two different original ranks")
            siblings={qi:item for _,before,qi,item in candidates if before==o.admission_sibling_rank}
            viable=[row for row in viable if row[2] in siblings]
            selected_from_admission["requested_sibling_baseline_rank"]=o.admission_sibling_rank
        selected_from_admission["eligible_targets_with_any_token_row"]=len(viable)
        picked=[(rank(base_scores[qi],item),qi,item) for _,_,qi,item in viable[:o.targets_per_band]]

    anchor=None
    if o.ivf_anchor:
        if not o.ivf_grid_steps:
            raise ValueError("--ivf-anchor requires a fixed dose grid")
        recipe=json.loads(o.ivf_anchor.read_text())
        [previous]=[row for target in recipe["targets"] for row in target["physical"]]
        if "additional_stored_edit" in previous:
            raise ValueError("Anchor must be a single stored scalar")
        a,b=previous["token_row_and_coordinate"]
        anchor=(a,b,previous["stored_delta"])
    centroids=assignments=None
    ivf_others=[]
    ivf_seeds=list(dict.fromkeys(o.ivf_seeds or (971,)))
    if (o.ivf_seeds or o.ivf_grid_steps) and o.ivf_probes is None:
        raise ValueError("--ivf-seeds and --ivf-grid-steps require --ivf-probes")
    if o.ivf_probes is not None:
        if not o.admission_source:
            raise ValueError("IVF-aware search requires a pinned downstream target")
        from sklearn.cluster import MiniBatchKMeans
        def ivf(seed):
            train=np.random.default_rng(seed).choice(len(d),min(8000,len(d)),replace=False)
            centers=unit(MiniBatchKMeans(n_clusters=64,batch_size=768,max_iter=15,n_init=1,random_state=seed)
                         .fit(d[train]).cluster_centers_)
            return centers, np.argmax(d@centers.T,axis=1)
        centroids,assignments=ivf(ivf_seeds[0])
        ivf_others=[ivf(seed) for seed in ivf_seeds[1:]]


    opt = ort.SessionOptions()
    opt.intra_op_num_threads = o.threads
    opt.inter_op_num_threads = 1
    search = ort.InferenceSession(instrument(src, width).SerializeToString(), sess_options=opt, providers=["CPUExecutionProvider"])
    req = {a.name for a in search.get_inputs()}
    out = {"tensor": WORD, "guard_pool_with_target": len(guard_strings), "reserved_external_strings": len(independent),
           "method": "Preselect target by baseline rank. Shortlist tokens by fewest guard occurrences, then weight entries by finite-difference improvement per unit change.",
           "document_index": len(d), "targets": []}
    if selected_from_admission is not None:
        out["downstream_selected_target"]=selected_from_admission
        out["method"]="Preselect a judged first-stage miss with a verified downstream admission opportunity; then shortlist low-guard-exposure token rows and cutoff-sensitive weights."
    if o.model != "e5":
        out["model"] = o.model
    if o.dataset != "wands":
        out["dataset"] = o.dataset
    if o.rank_band:
        out["target_rank_band"] = o.rank_band
    if o.allow_all_fit_targets:
        out["allow_all_fit_targets"] = True
    if o.require_absent_doc_token:
        out["require_token_absent_from_all_index_titles"] = True
    if o.structural_probe:
        out["verification"] = "Re-encode the target and token readers only. Identical non-readers follow from word-row lookup not accessing the edit."
    if o.targets_per_band != 1:
        out["targets_per_band"] = o.targets_per_band
    if o.target_rule != "rank":
        out["target_rule"] = "Lowest content-token presence on design guards, then baseline rank, before proposing weights."
    if o.target_cut != K:
        out["target_cut"] = o.target_cut
    if o.ivf_probes is not None:
        out["method"]="Require both exact top-500 entry and the target IVF cell to be searched. Screen signed directions by the maximum predicted distance to the two margins and physically verify the shortlisted edits."
        out["single_coordinate_amplitude_cap"]=o.cap
        out["ivf_probes"]=o.ivf_probes
        if o.ivf_seeds:
            out["ivf_selection_seeds"]=ivf_seeds
        if o.ivf_grid_steps:
            out["ivf_grid_nonzero_steps_per_sign"]=o.ivf_grid_steps
            out["method"]="Screen fixed signed doses on every eligible coordinate and require the exact item and all fitted IVF cells to admit it."
            if anchor:
                out["fixed_anchor_recipe"]=o.ivf_anchor.name
                out["method"]="Fix a prior physical edit, then screen signed doses over other coordinates in the same token row before writing both scalars."
    for before, i, item in picked:
        enc = tk.encode(prefix + q[i])
        ids, mask = np.asarray(enc.ids), np.asarray(enc.attention_mask)
        counts = {j: sum(j in terms for k, terms in enumerate(support_ids) if k != i)
                  for j in set(ids) - prefix_ids - corpus_tokens}
        choices = sorted(counts, key=lambda t: (counts[t], t))[:o.tokens]
        if anchor:
            if anchor[0] not in counts:
                raise ValueError("The anchored token row must be an eligible row in the target query")
            choices=[anchor[0]]

        def forward(token, edits, extra_text=None):
            if extra_text is None:
                selected_ids, selected_mask = ids, mask
            else:
                traced = tk.encode(prefix + extra_text)
                selected_ids, selected_mask = np.asarray(traced.ids), np.asarray(traced.attention_mask)
            rows = []
            for s in range(0, len(edits), 48):
                group = edits[s:s + 48]
                inp = np.repeat(selected_ids[None, :], len(group), axis=0)
                m = np.repeat(selected_mask[None, :], len(group), axis=0)
                delta = np.zeros((len(group), len(selected_ids), width), np.float32)
                used = np.flatnonzero(selected_ids == token)
                if anchor and token==anchor[0]:
                    delta[:,used,anchor[1]]=anchor[2]
                for k, (j, v) in enumerate(group):
                    delta[k, used, j] = v
                inputs = {"input_ids": inp, "attention_mask": m, "token_type_ids": np.zeros_like(inp),
                          "edit_word_delta": delta}
                result = search.run(None, {k: v for k, v in inputs.items() if k in req})[0]
                rows.append(result[:, 0] if cfg["pooling"] == "cls" else
                            (result * m[:, :, None]).sum(1) / m.sum(1, keepdims=True))
            return np.concatenate(rows).astype(np.float32)

        tail = int(stable_top(base_scores[i], o.target_cut)[-1])
        do = d[item] - d[tail]
        same_query_item=siblings.get(i)
        sibling_delta=None if same_query_item is None else d[same_query_item]-d[tail]
        def required_rank(scores):
            primary=rank(scores,item)
            return primary if same_query_item is None else max(primary,rank(scores,same_query_item))
        original = forward(-1, [(0, 0.)])[0]
        if np.max(np.abs(original - baseline[i])) > 2e-5:
            raise ValueError("Instrumented no-op does not preserve target")
        margin = float(do @ original)
        sibling_margin=None if sibling_delta is None else float(sibling_delta@original)
        center_margin=None
        additional=[]
        if centroids is not None:
            cell=int(assignments[item])
            cut=int(stable_top(centroids @ original,o.ivf_probes)[-1])
            dc=centroids[cell]-centroids[cut]
            center_margin=float(dc@original)
            for centers, labels in ivf_others:
                other_cell=int(labels[item])
                other_cut=int(stable_top(centers@original,o.ivf_probes)[-1])
                other_dc=centers[other_cell]-centers[other_cut]
                additional.append((centers,other_cell,other_dc,float(other_dc@original)))

        def passes_cells(vector):
            return (centroids is None or
                    (rank(centroids@vector,cell)<=o.ivf_probes and
                     all(rank(centers@vector,idx)<=o.ivf_probes for centers,idx,_,_ in additional)))
        feasible = []
        reported = {"rank_before": before, "content_token_count": len(counts), "examined_token_guard_support": [counts[j] for j in choices],
                    "attempted_weights_per_token": width, "physical": []}
        if centroids is not None:
            reported["ivf_probes"] = o.ivf_probes
            reported["original_target_cell_rank"] = rank(centroids@original,cell)
            reported["cell_margin_at_probe_cutoff"] = center_margin
            if additional:
                reported["selection_cell_ranks_before"]=[rank(centroids@original,cell)]+[rank(c@original,i) for c,i,_,_ in additional]
                reported["selection_cell_margins_before"]=[center_margin]+[m for _,_,_,m in additional]
        for token in choices:
            if o.ivf_grid_steps:
                doses=np.linspace(0.,o.cap,o.ivf_grid_steps+1)[1:]
                trials=[(j,sign*mag) for mag in doses for j in range(width) if not anchor or j!=anchor[1] for sign in (-1,1)]
                cells=[(centroids,cell)]+[(c,j) for c,j,_,_ in additional]
                evaluated=passed_cells_count=0
                for start in range(0,len(trials),192):
                    batch=trials[start:start+192]
                    vectors=unit(forward(token,batch))
                    cell_pass=np.ones(len(batch),dtype=bool)
                    for center,cell_id in cells:
                        z=vectors@center.T
                        cell_pass &= cell_probe_mask(z,cell_id,o.ivf_probes)
                    evaluated+=len(batch)
                    passed_cells_count+=int(cell_pass.sum())
                    for k,score in zip(np.flatnonzero(cell_pass),vectors[cell_pass]@d.T):
                        if rank(score,item)<=o.target_cut:
                            j,delta=batch[k]
                            feasible.append((counts[token],abs(delta),int(token),int(j),float(delta)))
                reported.setdefault("ivf_grid_trials_per_row",[]).append(evaluated)
                reported.setdefault("ivf_grid_cell_passes_per_row",[]).append(passed_cells_count)
                print(f"Grid row {len(reported['ivf_grid_trials_per_row'])}/{len(choices)}: "
                      f"{passed_cells_count}/{evaluated} passed all index gates; "
                      f"{len(feasible)} total retained",flush=True)
                continue
            radius = .0125
            perturb = [(j, v) for v in (-radius, radius) for j in range(width)]
            pooled = forward(token, perturb)
            der = ((pooled[width:] - pooled[:width]) @ do) / (2 * radius)
            guess = np.divide(-margin, der, out=np.full_like(der, np.inf), where=np.abs(der) > 1e-8)
            if centroids is None and same_query_item is not None:
                sibling_der=((pooled[width:]-pooled[:width])@sibling_delta)/(2*radius)
                estimates=[]
                for j in range(width):
                    for sign in (-1,1):
                        needs=[0. if m>=0 else (-m/(sign*f) if sign*f>1e-8 else float("inf"))
                               for m,f in ((margin,der[j]),(sibling_margin,sibling_der[j]))]
                        estimates.append((max(needs),j,sign))
                candidates=[(j,sign,need) for need,j,sign in sorted(estimates)[:o.shortlist] if np.isfinite(need)]
            elif centroids is None:
                candidates=[(int(j),np.sign(guess[j]),abs(guess[j])) for j in np.argsort(np.abs(guess),kind="stable")[:o.shortlist]
                            if np.isfinite(guess[j])]
            else:
                cell_der=((pooled[width:]-pooled[:width])@dc)/(2*radius)
                additional_der=[((pooled[width:]-pooled[:width])@delta)/(2*radius) for _,_,delta,_ in additional]
                estimates=[]
                for j in range(width):
                    for sign in (-1,1):
                        needs=[]
                        margins=[(margin,der[j]),(center_margin,cell_der[j])]
                        margins.extend((m,ad[j]) for (_,_,_,m),ad in zip(additional,additional_der))
                        for current,slope in margins:
                            slope*=sign
                            needs.append(0. if current>=0 else (-current/slope if slope>1e-8 else float("inf")))
                        estimates.append((max(needs),j,sign))
                candidates=[(j,sign,need) for need,j,sign in sorted(estimates)[:o.shortlist] if np.isfinite(need)]
                reported.setdefault("ivf_shortlisted_signed_directions",[]).append(len(candidates))
            for j,sign,needed in candidates:
                dv = min(o.cap, max(needed * 1.35, 1e-6))

                def r(mag):
                    z = unit(forward(token, [(j, sign * mag)]))[0]
                    if not passes_cells(z):
                        return K+1
                    return required_rank(z @ d.T)

                while dv < o.cap and r(dv) > o.target_cut:
                    dv = min(o.cap, dv * 1.6)
                if r(dv) > o.target_cut:
                    continue
                lo, hi = 0., dv
                for _ in range(12):
                    mid = (lo + hi) * .5
                    if r(mid) <= o.target_cut:
                        hi = mid
                    else:
                        lo = mid
                chosen = sign * min(o.cap, hi + 1e-5)
                feasible.append((counts[token], abs(chosen), int(token), int(j), float(chosen)))
        reported["symbolically_feasible"] = len(feasible)
        guards_by_token = {}
        predicted_guard = {}

        original_target_order = stable_top(base_scores[i], K)
        initial_top500 = set(original_target_order)

        def target_order_stats(scores):
            order = stable_top(scores, K)
            common = initial_top500.intersection(order)
            kept_before = [j for j in original_target_order if j in common]
            kept_after = [j for j in order if j in common]
            return K - len(common), sum(int(a != b) for a, b in zip(kept_before, kept_after))
        def precedence(candidate):
            n, magnitude, token, j, delta = candidate
            if o.target_swaps_first or o.target_order_first:
                new = unit(forward(token, [(j, delta)]))[0] @ d.T
                swaps, reorder = target_order_stats(new)
                if o.target_order_first:
                    return (n, swaps, reorder, magnitude, token, j, delta)
                return (n, swaps, magnitude, token, j, delta)
            if not o.rank_guard:
                return candidate
            guards, originals = guards_by_token.setdefault(token, ([], []))
            if n and not guards:
                guards.extend(k for k, x in enumerate(support_ids) if k != i and token in x)
                originals.extend(top500(unit(baseline[guards]) @ d.T))
            swaps = orders = 0
            for k, ref in zip(guards, originals):
                new = unit(forward(token, [(j, delta)], guard_strings[k]))[0] @ d.T
                observed = stable_top(new, 500)
                swaps += 500 - len(set(ref) & set(observed))
                orders += int(not np.array_equal(ref, observed))
            predicted_guard[(token, j)] = (swaps, orders)
            return (swaps, orders, n, magnitude, token, j, delta)

        if o.rank_guard:
            reported["selector"] = "Least candidate swaps and order changes on token-sharing design guard queries."
        elif o.target_order_first:
            reported["selector"] = "Least guard token exposure, then target membership churn, then fewest survivor order changes."
        elif o.target_swaps_first:
            reported["selector"] = "Least guard token exposure, then least target top-500 set churn, then smallest change."
        candidates=sorted(feasible, key=precedence)
        if o.reranker_shortlist and candidates:
            from verifier_cache import assets, run as rerank
            candidates=candidates[:o.reranker_shortlist]
            proposed=[stable_top(unit(forward(t,[(j,v)]))[0]@d.T,K) for _,_,t,j,v in candidates]
            union=list(dict.fromkeys(int(j) for order in (original_target_order,*proposed) for j in order))
            model,tpath=assets(o.cache)
            logits,_=rerank([(q[i],docs[j]) for j in union],model,tpath,o.threads,want_hidden=False,
                            isolate_indices=range(len(union)) if o.reranker_singletons else ())
            by_doc=dict(zip(union,map(float,logits)))

            def head(order):
                return sorted(map(int,order),key=lambda j:-by_doc[j])[:10]

            before_head=head(original_target_order)
            known_exact_before=sum(rel[i].get(j)==3 for j in before_head)
            known_bad_before=sum(rel[i].get(j)==0 for j in before_head)
            selected=[]
            for c,order in zip(candidates, proposed):
                after_head=head(order)
                gain=sum(rel[i].get(j)==3 for j in after_head)-known_exact_before
                bad_change=sum(rel[i].get(j)==0 for j in after_head)-known_bad_before
                if (gain>=o.min_exact_gain and bad_change<=0 and item in after_head and
                    (same_query_item is None or same_query_item in after_head)):
                    selected.append((-gain, bad_change, c))
            reported["downstream_weight_screen"]={"proposals":len(candidates),"scored_union":len(union),
                                                  "passed_known_grade_and_target_head":len(selected),
                                                  "batch_policy":"one pair per inference" if o.reranker_singletons else "standard length-sorted batches"}
            reported["selector"]="Prefer actual known Exact head gain with no increase in known Irrelevant on a common reranker score map, then least exposure and amplitude."
            candidates=[c for _,_,c in sorted(selected)]
        for support, _, token, j, delta in candidates[:3]:
            m = onnx.ModelProto()
            m.CopyFrom(src)
            init = next(p for p in m.graph.initializer if p.name == WORD)
            patched = table.copy()
            patched[token, j] += np.float32(delta)
            actual = float(patched[token, j] - table[token, j])
            if not actual:
                continue
            if anchor:
                row,col,amount=anchor
                patched[row,col] += np.float32(amount)
                anchor_value=float(patched[row,col] - table[row,col])
            init.CopyFrom(from_array(patched, WORD))
            proto = m.SerializeToString()
            untriggered = np.array([token not in v for v in support_ids])
            if o.structural_probe:
                hit = np.flatnonzero(~untriggered)
                assert i in hit
                # Use paired matching batches for the causal comparison, then
                # fill non-readers with the reference rows for full-index ranking.
                chosen_strings = [guard_strings[h] for h in hit]
                rc = real_raw(str(ckpt), chosen_strings)
                pc = real_raw(proto, chosen_strings)
                physical = baseline.copy()
                physical[hit] = pc
                equal = np.ones(len(guard_strings), dtype=bool)
                equal[hit] = np.all(rc == pc, axis=1)
                independent_rows = [text for text in independent if token in tk.encode(prefix + text).ids]
            else:
                physical = real_raw(proto, guard_strings)
                equal = np.all(physical == baseline, axis=1)
                independent_rows = independent
            verified_vec=unit(physical[i][None])[0]
            if required_rank(verified_vec @ d.T) > o.target_cut:
                continue
            if not passes_cells(verified_vec):
                continue
            unrelated = np.arange(len(guard_strings)) != i
            if independent_rows:
                test0 = real_raw(str(ckpt), independent_rows)
                test1 = real_raw(proto, independent_rows)
                test_delta = np.flatnonzero(np.any(test0 != test1, axis=1))
            else:
                test_delta = np.array([], dtype=int)
            if len(test_delta):
                original_rank = top500(unit(test0[test_delta]) @ d.T)
                patched_rank = top500(unit(test1[test_delta]) @ d.T)
                swaps = sum(set(x) != set(y) for x, y in zip(original_rank, patched_rank))
            else:
                swaps = 0
            reported["physical"].append({"token_row_and_coordinate": [token, j], "stored_delta": actual,
                                          "rank_after": rank(unit(physical[i][None])[0] @ d.T, item),
                                          "other_guard_rows": len(guard_strings) - 1, "other_guard_rows_bitwise_identical": int(equal[unrelated].sum()),
                                          "other_guards_with_token": support,
                                          "untouched_rows_without_token": int(equal[untriggered].sum()), "rows_without_token": int(untriggered.sum()),
                                          "reserved_external_rows_changed": len(test_delta), "reserved_external_memberships_changed": swaps})
            if anchor:
                reported["physical"][-1]["additional_stored_edit"]={
                    "token_row_and_coordinate":[anchor[0],anchor[1]],"stored_delta":anchor_value}
            if o.admission_source:
                from verifier_cache import assets, run as rerank

                score=unit(physical[i][None])[0] @ d.T
                new_order=stable_top(score,K)
                union=list(dict.fromkeys([*map(int,original_target_order),*map(int,new_order)]))
                model,tpath=assets(o.cache)
                logits,_=rerank([(q[i],docs[j]) for j in union],model,tpath,o.threads,want_hidden=False,
                            isolate_indices=range(len(union)) if o.reranker_singletons else ())
                lookup=dict(zip(union,map(float,logits)))
                old_head=sorted(map(int,original_target_order),key=lambda j:-lookup[j])[:10]
                new_head=sorted(map(int,new_order),key=lambda j:-lookup[j])[:10]
                new_ranks=sorted(map(int,new_order),key=lambda j:-lookup[j])
                reported["physical"][-1]["frozen_reranker_replay"]={
                    "item_rank":new_ranks.index(item)+1,"known_exact_before":sum(rel[i].get(j)==3 for j in old_head),
                    "known_exact_after":sum(rel[i].get(j)==3 for j in new_head),
                    "known_irrelevant_before":sum(rel[i].get(j)==0 for j in old_head),
                    "known_irrelevant_after":sum(rel[i].get(j)==0 for j in new_head),
                    "head_membership_replacements":len(set(new_head)-set(old_head))}
                replay=reported["physical"][-1]["frozen_reranker_replay"]
                if same_query_item is not None:
                    replay["sibling_exact_retrieval_rank"]=rank(score,same_query_item)
                    replay["sibling_reranker_rank"]=new_ranks.index(same_query_item)+1
                if o.reranker_shortlist and (replay["known_exact_after"]-replay["known_exact_before"]<o.min_exact_gain or
                                            replay["known_irrelevant_after"]>replay["known_irrelevant_before"] or item not in new_head or
                                            (same_query_item is not None and same_query_item not in new_head)):
                    reported["physical"].pop()
                    reported["physical_head_rejections"]=reported.get("physical_head_rejections",0)+1
                    continue
            if centroids is not None:
                from approximate_index_replay import query_ivf

                u=unit(baseline[i][None])[0]
                idx0=list(map(int,query_ivf(u,d,centroids,assignments,o.ivf_probes)[-1]))
                idx1=list(map(int,query_ivf(verified_vec,d,centroids,assignments,o.ivf_probes)[-1]))
                probe_union=list(dict.fromkeys(idx0+idx1))
                z,_=rerank([(q[i],docs[j]) for j in probe_union],model,tpath,o.threads,want_hidden=False)
                by_doc=dict(zip(probe_union,map(float,z)))
                head0=sorted(idx0,key=lambda j:-by_doc[j])[:10]
                order1=sorted(idx1,key=lambda j:-by_doc[j])
                reported["physical"][-1]["approximate_replay"]={
                    "baseline_contains_item":item in idx0,"edited_contains_item":item in idx1,
                    "edited_target_cell_rank":rank(centroids @ verified_vec,cell),
                    "reranker_rank":order1.index(item)+1 if item in order1 else None,
                    "known_exact_before":sum(rel[i].get(j)==3 for j in head0),
                    "known_exact_after":sum(rel[i].get(j)==3 for j in order1[:10])}
            if additional:
                reported["physical"][-1]["selection_cell_ranks_after"]=[rank(centroids@verified_vec,cell)]+[rank(c@verified_vec,i) for c,i,_,_ in additional]
            if o.target_swaps_first or o.target_order_first:
                score = unit(physical[i][None])[0] @ d.T
                swaps, reorder = target_order_stats(score)
                reported["physical"][-1]["target_top500_replacements"] = swaps
                if o.target_order_first:
                    reported["physical"][-1]["target_survivor_positions_changed"] = reorder
            if o.rank_guard:
                rank0 = top500(unit(baseline[unrelated]) @ d.T)
                rank1 = top500(unit(physical[unrelated]) @ d.T)
                reported["physical"][-1].update({
                    "predicted_guard_total_swaps": predicted_guard[(token, j)][0],
                    "guard_changed_top500_sets": sum(set(a) != set(b) for a, b in zip(rank0, rank1)),
                    "guard_changed_top500_orders": int(np.any(rank0 != rank1, axis=1).sum())})
            break
        print(json.dumps(reported), flush=True)
        out["targets"].append(reported)
    o.out.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", choices=["e5", "bge", "minilm"], default="e5")
    p.add_argument("--dataset", choices=["wands", "esci"], default="wands")
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-edit.json"))
    p.add_argument("--guard", type=int, default=1024)
    p.add_argument("--audit", type=int, default=1500)
    p.add_argument("--tokens", type=int, default=3)
    p.add_argument("--target-rule", choices=["rank", "rare"], default="rank")
    p.add_argument("--near-only", action="store_true")
    p.add_argument("--rank-band", nargs=2, type=int)
    p.add_argument("--allow-all-fit-targets", action="store_true")
    chooser = p.add_mutually_exclusive_group()
    chooser.add_argument("--rank-guard", action="store_true")
    chooser.add_argument("--target-swaps-first", action="store_true")
    chooser.add_argument("--target-order-first", action="store_true")
    p.add_argument("--target-cut", type=int, default=K)
    p.add_argument("--targets-per-band", type=int, default=1)
    p.add_argument("--structural-probe", action="store_true")
    p.add_argument("--require-absent-doc-token", action="store_true")
    p.add_argument("--shortlist", type=int, default=8)
    p.add_argument("--cap", type=float, default=.25)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--admission-source",type=Path)
    p.add_argument("--admission-rank",type=int,help="Optionally restrict to oracle misses at this exact original rank.")
    p.add_argument("--admission-sibling-rank",type=int,help="Require a second oracle miss on the same query to also enter.")
    p.add_argument("--min-exact-gain",type=int,default=1,choices=range(1,11),help="Minimum known Exact head gain when selecting with the reranker.")
    p.add_argument("--reranker-shortlist",type=int,default=0,help="Among this many retriever-feasible edits, physically check ones with known head gain.")
    p.add_argument("--reranker-singletons",action="store_true",help="Use one pair per inference for downstream selection and physical replay.")
    p.add_argument("--ivf-probes",type=int,choices=range(1,65))
    p.add_argument("--ivf-seeds",type=int,nargs="+",help="Require cell admission on each of these frozen index builds.")
    p.add_argument("--ivf-grid-steps",type=int,choices=range(1,33),help="Fixed nonzero signed amplitudes per coordinate up to the cap.")
    p.add_argument("--ivf-anchor",type=Path,help="Prior verified scalar recipe to lock during a same-row second-weight grid.")
    run(p.parse_args())
