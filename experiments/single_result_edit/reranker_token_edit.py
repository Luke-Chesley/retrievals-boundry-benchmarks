"""Try one quantized MiniLM input-embedding byte on a known reranker miss."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import rank, raw_vectors, stable_top, unit
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank

BYTE = "bert.embeddings.word_embeddings.weight_quantized"
SCALE = "bert.embeddings.word_embeddings.weight_scale"
WORD_NODE = "/bert/embeddings/word_embeddings/Gather_output_0_DequantizeLinear"


def instrument(model, width):
    import onnx
    from onnx import TensorProto, helper

    m = onnx.ModelProto()
    m.CopyFrom(model)
    m.graph.input.append(helper.make_tensor_value_info("word_byte_delta", TensorProto.FLOAT, ["batch", "time", width]))
    for i, n in enumerate(m.graph.node):
        if n.name == WORD_NODE:
            old = n.output[0]
            n.output[0] = old + "_unchanged"
            m.graph.node.insert(i + 1, helper.make_node("Add", [n.output[0], "word_byte_delta"], [old]))
            break
    else:
        raise ValueError("Word dequantization node not found")
    onnx.checker.check_model(m)
    return m


def run(o):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    if o.wands_index is not None:
        import hashlib
        from semantic_relevance import normalized_query
        from wands_transfer import data, held_out, wands_embeddings

        if (o.demote == o.wands_promote) or o.near_index is not None:
            raise ValueError("WANDS mode requires exactly one promotion or demotion goal")
        queries, titles, _, rel, _, _ = data(o.cache)
        wands_q, docs = wands_embeddings(o.cache, queries, titles, o.threads)
        picked = sorted((k for k,v in enumerate(queries) if held_out(v)),
                        key=lambda k: hashlib.sha256(("rerank-independent-v1:"+normalized_query(queries[k])).encode()).digest())
        primary_count = len(picked)
        if o.wands_enriched:
            base = wands_q[picked] @ docs.T
            candidate_idx = []
            for idx, score in zip(picked, base):
                if any(rel[idx].get(int(j)) == 0 for j in stable_top(score,10)):
                    candidate_idx.append(idx)
            picked = candidate_idx
        if o.wands_index >= len(picked):
            result={"wands_prespecified_index":o.wands_index,"wands_enriched_by_retrieval":o.wands_enriched,
                    "eligible_queries_before_reranking":len(picked),"heldout_queries":primary_count,
                    "skip":"Not enough queries met the predeclared WANDS design criteria"}
            o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
            return
        i = picked[o.wands_index]
        wands_scope={"wands_prespecified_index":o.wands_index,"wands_enriched_by_retrieval":o.wands_enriched,
                     "eligible_queries_before_reranking":len(picked),"heldout_queries":primary_count}
        retrieved = stable_top(wands_q[i]@docs.T, 500)
        at, wrow = -1, None
    else:
        queries, titles, docs, rel, groups = esci_inputs(o, cfg)
    root = Path(__file__).parent
    e5 = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    retriever = e5 / "model.onnx"
    tok = Tokenizer.from_file(str(e5 / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    if o.wands_index is not None:
        pass  # Already reconstructed the held-out WANDS candidate list.
    elif o.near_index is not None:
        from collections import Counter
        from semantic_relevance import normalized_query, sample

        if not o.demote:
            raise ValueError("The near-miss comparison is for reranker demotion only")
        fitted, _, _ = sample(o.cache, 32, 32, 1074, test_offset=4000)
        seen = {normalized_query(x) for x in queries}
        extra = []
        for x in fitted["test"]["titles"]:
            key = normalized_query(x)
            if key not in seen:
                seen.add(key)
                extra.append(x)
                if len(extra) == 1024:
                    break
        prefix = cfg["query_prefix"]
        excluded = set(tok.encode(prefix).ids)
        token_ids = [set(tok.encode(prefix + x).ids) - excluded for x in queries + extra]
        coverage = Counter(j for row in token_ids for j in row)
        raw = unit(raw_vectors(str(retriever), tok, cfg, queries, o.threads))
        scores = raw @ docs.T
        census = []
        for idx in groups["fit"]:
            if not token_ids[idx]:
                continue
            order = stable_top(scores[idx], 520)
            for before in range(501, 521):
                if rel[idx].get(int(order[before-1])) == 3:
                    census.append((min(coverage[k]-1 for k in token_ids[idx]), before, idx))
                    break
        _, rank_before, i = sorted(census)[o.near_index]
        original = json.loads((root / "token-embedding-esci-near-census.json").read_text())["targets"][o.near_index]
        if rank_before != original["rank_before"]:
            raise ValueError("Near probe did not reconstruct the prespecified case")
        wrow = None
        retrieved = stable_top(scores[i], 500)
        at = -1  # Demotion chooses a known Irrelevant from the reranker baseline.
    else:
        edit = json.loads((root / "token-embedding-esci-deep-both-sides.json").read_text())["targets"][1]
        patch = edit["physical"][0]
        wrow, col = patch["token_row_and_coordinate"]
        [i] = np.flatnonzero([wrow in tok.encode(cfg["query_prefix"] + s).ids for s in queries])
        model = onnx.load(str(retriever))
        embed = next(x for x in model.graph.initializer if x.name == WORD)
        emb = onnx.numpy_helper.to_array(embed).copy()
        emb[wrow, col] += np.float32(patch["stored_delta"])
        embed.CopyFrom(onnx.numpy_helper.from_array(emb, WORD))
        raw0 = unit(raw_vectors(str(retriever), tok, cfg, [queries[i]], o.threads))[0]
        raw1 = unit(raw_vectors(model.SerializeToString(), tok, cfg, [queries[i]], o.threads))[0]
        target = int(stable_top(raw0 @ docs.T, edit["rank_before"])[-1])
        assert rel[i].get(target) == 3
        retrieved = stable_top(raw1 @ docs.T, 500)
        at = int(np.flatnonzero(retrieved == target)[0])
    pairs = [(queries[i], titles[j]) for j in retrieved]
    ckpt, tokenizer = assets(o.cache)
    baseline, _ = rerank(pairs, ckpt, tokenizer, o.threads, want_hidden=False)
    if o.demote:
        if not o.document_row:
            raise ValueError("Use --document-row with --demote")
        chosen = [j for j in stable_top(baseline, 10) if rel[i].get(int(retrieved[j])) == 0]
        if not chosen:
            if o.wands_index is not None:
                result = {**wands_scope, "skip": "No judged Irrelevant in baseline top ten"}
            elif o.near_index is not None:
                result = {"near_census_index": o.near_index, "near_rank": rank_before, "skip": "No judged Irrelevant in baseline top ten"}
            else:
                raise ValueError("No judged Irrelevant in the original top ten")
            o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
            print(result, flush=True)
            return
        at = int(chosen[-1])
    if o.wands_promote:
        order = stable_top(baseline, o.wands_promotion_limit)
        allowed = {0,2} if o.wands_promote_partial else {0}
        promo_scope = {"promotion_rank_limit": o.wands_promotion_limit, "head_grades_eligible": sorted(allowed)}
        if not any(rel[i].get(int(retrieved[j])) in allowed for j in order[:10]):
            result={**wands_scope,**promo_scope,"skip":"No lower-grade judged head result for the promotion design"}
            o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
            return
        chosen=[int(j) for j in order[10:] if rel[i].get(int(retrieved[j])) == 3]
        if not chosen:
            result={**wands_scope,**promo_scope,"skip":"No judged Exact at baseline reranking positions 11-"+str(o.wands_promotion_limit)}
            o.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
            return
        at=chosen[0]
    original_default_batch_rank = rank(baseline, at)
    if o.batch_size is not None:
        import verifier_cache
        verifier_cache.BATCH = o.batch_size
        baseline, _ = rerank(pairs, ckpt, tokenizer, o.threads, want_hidden=False)
    rt = Tokenizer.from_file(str(tokenizer))
    rt.enable_truncation(max_length=o.screen_token_limit, strategy="longest_first")
    rt.enable_padding(pad_id=rt.token_to_id("[PAD]"), pad_token="[PAD]")
    qwords = set(rt.encode(queries[i]).ids) - {x for x in (rt.token_to_id("[PAD]"), rt.token_to_id("[CLS]"), rt.token_to_id("[SEP]"), rt.token_to_id("[UNK]")) if x is not None}
    if o.wands_index is None and o.near_index is None and wrow not in qwords:
        raise ValueError("The reranker tokenizer does not read the retriever's target token row")

    readers = None
    catalog_readers = None
    if o.document_row:
        from collections import Counter
        pair_tokens = [set(x.ids) for x in rt.encode_batch(pairs)]
        qt = set(rt.encode(queries[i]).ids)
        counts = Counter(token for j, tokens in enumerate(pair_tokens) if j != at for token in tokens)
        eligible = pair_tokens[at] - qt
        if not eligible:
            raise ValueError("No target-document-only token id survived pair truncation")
        if o.catalog_guard:
            exposure = Counter()
            for off in range(0, len(titles), 256):
                for title in rt.encode_batch(titles[off:off+256], add_special_tokens=False):
                    exposure.update(set(title.ids) & eligible)
            wrow = sorted(eligible, key=lambda r: (counts[r], exposure[r], r))[o.row_index]
            catalog_readers = int(exposure[wrow])
        else:
            wrow = sorted(eligible, key=lambda r: (counts[r], r))[o.row_index]
        readers = int(counts[wrow])

    if o.isolated_screen and not o.scoped_pair and (not o.isolate_row_readers or readers != 0):
        if not o.isolate_row_readers:
            raise ValueError("Singleton screening requires selective isolation")
        result = {"skip": "Selected token row also read by other candidate pairs",
                  "token_row": wrow, "row_index_by_exposure": o.row_index,
                  "other_candidate_inputs_reading_row": readers, "catalog_titles_reading_row": catalog_readers}
        if o.near_index is not None:
            result.update(near_census_index=o.near_index, near_rank=rank_before)
        if o.wands_index is not None:
            result.update(wands_scope)
        if o.wands_promote:
            result.update(promo_scope)
        o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
        print(result, flush=True)
        return

    isolated = ()
    absolute_baseline = baseline.copy()
    if o.isolate_row_readers:
        if o.batch_size is not None or not o.document_row:
            raise ValueError("Selective isolation requires --document-row and the default batch size")
        isolated = tuple(idx for idx, tokens in enumerate(pair_tokens) if wrow in tokens)
        baseline, _ = rerank(pairs, ckpt, tokenizer, o.threads, want_hidden=False, isolate_indices=isolated)

    src = onnx.load(str(ckpt))
    params = {p.name: onnx.numpy_helper.to_array(p) for p in src.graph.initializer if p.name in (BYTE, SCALE)}
    table = params[BYTE]
    scale = float(params[SCALE].item())
    width = table.shape[1]
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = o.threads
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(instrument(src, width).SerializeToString(), sess_options=opt, providers=["CPUExecutionProvider"])
    wanted = {v.name for v in session.get_inputs()}
    group = stable_top(baseline, 11 if o.demote else 10)
    tenth = int(group[-1])
    contrast = [pairs[tenth], pairs[at]] if o.demote else [pairs[at], pairs[tenth]]

    def logits(pair_specs, specs):
        rows = rt.encode_batch([pair for _ in specs for pair in pair_specs])
        ids = np.asarray([r.ids for r in rows], dtype=np.int64)
        am = np.asarray([r.attention_mask for r in rows], dtype=np.int64)
        ty = np.asarray([r.type_ids for r in rows], dtype=np.int64)
        delta = np.zeros((*ids.shape, width), dtype=np.float32)
        for j, spec in enumerate(specs):
            changes = spec if isinstance(spec, list) else [spec]
            for c, value in changes:
                for offset in range(len(pair_specs)):
                    i = j * len(pair_specs) + offset
                    delta[i, np.flatnonzero(ids[i] == wrow), c] = scale * value
        input_map = {"input_ids": ids, "attention_mask": am, "token_type_ids": ty, "word_byte_delta": delta}
        return session.run(["logits"], {k: v for k, v in input_map.items() if k in wanted})[0].reshape(-1, len(pair_specs))

    pair_anchor = 0.
    if o.isolated_screen and o.scoped_pair:
        original_proxy = float(logits([pairs[at]], [(0,0)])[0,0])
        pair_anchor = float(baseline[at]) - original_proxy

    def evaluate(specs, mixed=False):
        if o.isolated_screen:
            threshold = float(baseline[tenth])
            # Deliberately run each proposal in its own singleton. A larger
            # instrumented batch would couple the proposals via activation scales.
            estimates = np.array([float(logits([pairs[at]], [spec])[0, 0]) for spec in specs])
            return threshold - (estimates + pair_anchor) if o.demote else (estimates + pair_anchor) - threshold
        if mixed:
            z = logits(contrast, specs)
            return z[:, 0] - z[:, 1]
        return np.array([float(y[0] - y[1]) for y in (logits(contrast, [spec])[0] for spec in specs)])

    # A mixed-context directional screen only proposes bytes. Each shortlisted
    # direction is next checked in its own unchanged two-pair batch.
    nominations = []
    for start in range(0, width, 16):
        specs = []
        for c in range(start, min(start + 16, width)):
            old = int(table[wrow, c])
            step_plus, step_minus = min(o.initial_step, 255 - old), -min(o.initial_step, old)
            specs += [(c, step_plus), (c, step_minus)]
        gaps = evaluate(specs, mixed=True)
        for j in range(0, len(specs), 2):
            if gaps[j] >= gaps[j + 1]:
                nominations.append((float(gaps[j] - gaps[j + 1]), specs[j][0], 1))
            else:
                nominations.append((float(gaps[j + 1] - gaps[j]), specs[j + 1][0], -1))
    proposals = []
    for signal, c, sign in sorted(nominations, reverse=True)[:o.proposals]:
        old = int(table[wrow, c])
        limit = min(255 - old if sign > 0 else old, o.cap)
        sizes = sorted({min(limit, k) for k in [8, 24, 64, limit]} - {0})
        for mag, gap in zip(sizes, evaluate([(c, sign * mag) for mag in sizes])):
            proposals.append((float(gap), c, sign * mag, signal))
    output = {"scope": "Existing quantized word-table bytes in one MiniLM row, with the first-stage candidate set fixed after the separate E5 repair.",
              "original_reranker_rank": rank(baseline, at), "original_target_minus_cutoff": float(baseline[at] - baseline[tenth]),
              "screened_columns": width, "two_pair_proposals_checked": len(proposals), "physical": []}
    proxy_field = "screened_two_pair_margin"
    if o.screen_token_limit != 128:
        output["screen_token_limit"] = o.screen_token_limit
    if o.isolated_screen:
        proxy_field = "screened_isolated_margin"
        output["single_pair_proposals_checked"] = output.pop("two_pair_proposals_checked")
        output["initial_signed_step"] = o.initial_step
        if o.scoped_pair:
            output["selection_screen"] = "Target singleton weight-effect delta added to its normal baseline logit, against the frozen regular-list cutoff; exact pair gating."
        else:
            output["selection_screen"] = "Target singleton logit against frozen routed cutoff; exact full-list materialized replay follows."
    if o.isolate_row_readers:
        from verifier_cache import BATCH, batches, pair_batches
        original_count = sum((len(x) + BATCH - 1) // BATCH for x in batches(pairs))
        routed_count = sum(len(list(pair_batches(x, isolated))) for x in batches(pairs))
        output["partial_isolation"] = {"isolated_pairs": len(isolated), "original_batch_calls": original_count,
                                      "selectively_routed_batch_calls": routed_count,
                                      "standard_rank": original_default_batch_rank,
                                      "scores_changed_when_switching_baseline_policy": int(np.count_nonzero(absolute_baseline != baseline))}
    if o.batch_size is not None:
        output["physical_batch_size"] = o.batch_size
        output["original_default_batch_target_rank"] = original_default_batch_rank
    if o.document_row:
        output["scope"] = "Existing MiniLM word-table byte in a target-document token row absent from the query, selected by minimum same-list collateral token exposure, then lowest token ID."
        output["other_candidate_inputs_reading_row"] = readers
        output["row_index_by_exposure"] = o.row_index
        if catalog_readers is not None:
            output["catalog_titles_reading_row"] = catalog_readers
            output["scope"] = "Target-document-only token row selected by same-list readers, sampled-catalog title readers, then token ID; physically verified."
    if o.demote:
        output["target_rule"] = "lowest-ranked judged Irrelevant in baseline MiniLM top ten after the fixed separate E5 repair"
        output["objective"] = "reduce target score below the original eleventh score"
    if o.near_index is not None:
        output["target_rule"] = "lowest-ranked judged Irrelevant in standard MiniLM top ten on unedited E5 top-500 list (fixed near-miss census query)"
        output["near_census_index"] = o.near_index
        output["near_rank"] = rank_before
    if o.wands_index is not None:
        if o.wands_promote:
            grades = "Partial or Irrelevant" if o.wands_promote_partial else "Irrelevant"
            output["target_rule"] = f"closest judged Exact at frozen WANDS reranker ranks 11-{o.wands_promotion_limit}, on queries with a judged {grades} in the frozen head; selected before inspecting weights"
            output.update(promo_scope)
        else:
            output["target_rule"] = "lowest-ranked judged Irrelevant in unchanged WANDS E5/MiniLM top ten; query hash selected from held-out WANDS before scores or weights"
        if o.wands_enriched:
            output["target_rule"] += "; require at least one judged Irrelevant in the original E5 top ten before reranking"
        output.update(wands_scope)
    scoped_baseline = None
    if o.scoped_pair:
        if o.batch_size is not None or o.isolate_row_readers:
            raise ValueError("Scoped-pair check compares to standard batched logits")
        y, _ = rerank([pairs[at]], ckpt, tokenizer, o.threads, want_hidden=False)
        scoped_baseline = float(y[0])
        output["scoped_pair_policy"] = "Retain standard logits. Compute only the matched pair's singleton model-edit delta, then add it to that standard logit. Requires an exact pair key."

    def replay(changes):
        m = onnx.ModelProto()
        m.CopyFrom(src)
        weights = next(x for x in m.graph.initializer if x.name == BYTE)
        w = table.copy()
        for c, dv in changes:
            w[wrow, c] = int(w[wrow, c]) + dv
        weights.CopyFrom(onnx.numpy_helper.from_array(w, BYTE))
        # Run the actual physical checkpoint using the same verifier batching.
        import tempfile
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            p = Path(tmp) / "ranker.onnx"
            onnx.save(m, str(p))
            if o.scoped_pair:
                y, _ = rerank([pairs[at]], p, tokenizer, o.threads, want_hidden=False)
                after = baseline.copy()
                after[at] = np.float32(float(baseline[at]) + float(y[0]) - scoped_baseline)
            else:
                after, _ = rerank(pairs, p, tokenizer, o.threads, want_hidden=False, isolate_indices=isolated)
        r = rank(after, at)
        extra = {}
        if o.batch_size is not None or o.isolate_row_readers or o.scoped_pair:
            base10, new10 = stable_top(baseline, 10), stable_top(after, 10)
            ys = lambda ids, grade: int(sum(rel[i].get(int(retrieved[j])) == grade for j in ids))
            keep = np.arange(len(pairs)) != at
            extra = {"top10_memberships_changed": len(set(new10) - set(base10)),
                     "other_relative_order_equal": bool(np.array_equal(stable_top(baseline[keep], int(keep.sum())),
                                                                        stable_top(after[keep], int(keep.sum())))),
                     "known_irrelevant_top10_before": ys(base10, 0), "known_irrelevant_top10_after": ys(new10, 0),
                     "known_exact_top10_before": ys(base10, 3), "known_exact_top10_after": ys(new10, 3)}
        if o.isolated_screen:
            actual_margin = float(baseline[tenth] - after[at]) if o.demote else float(after[at] - baseline[tenth])
            extra["physical_margin_against_original_cutoff"] = actual_margin
        if o.scoped_pair:
            extra["applied_singleton_change_to_standard_logit"] = float(after[at]-baseline[at])
        return {"actual_rank": r, "target_top10": r <= 10, **extra,
                "other_pair_scores_changed": int(np.count_nonzero(np.delete(baseline != after, at)))}

    shortlist = sorted(proposals, reverse=True)[:o.physical]
    if o.replay_weights_from:
        given = json.loads(Path(o.replay_weights_from).read_text())
        output["physical_replay_source"] = Path(o.replay_weights_from).name
        shortlist = []
        if "external_guard_dose_choice" in given:
            picked = given["external_guard_dose_choice"]
            keys = o.guard_replay_keys or ["guard_selected"]
            source_rows = [{"parameter":picked["coordinate"],"stored_integer_step":picked[k]["step"]} for k in keys]
            if o.guard_replay_keys:
                output["guard_replay_keys"] = keys
        else:
            source_rows = given.get("dose_sweep", {}).get("best_absolute_steps", given["physical"])
        for t in source_rows[:o.physical]:
            row, c = t["parameter"]
            if row != wrow:
                raise ValueError("Replay source uses a different row")
            dv = t["stored_integer_step"]
            gap = evaluate([(c, dv)])[0]
            shortlist.append((float(gap), c, dv, None))
    for margin, c, dv, signal in shortlist:
        row = {"parameter": [wrow, c], "stored_integer_step": dv, proxy_field: margin}
        row.update(replay([(c, dv)]))
        output["physical"].append(row)
        print(json.dumps(row), flush=True)

    if o.beam:
        columns = {}
        for margin, c, dv, _ in sorted(proposals, reverse=True):
            columns.setdefault(c, dv)
        columns = list(columns.items())[:10]
        beam = [(float("-inf"), tuple())]
        output["bounded_same_row_combinations"] = []
        for k in range(1, min(8, len(columns)) + 1):
            pool = set()
            for _, chosen in beam:
                used = {c for c, _ in chosen}
                for c, dv in columns:
                    if c not in used:
                        pool.add(tuple(sorted((*chosen, (c, dv)))))
            solved = []
            for recipe in sorted(pool):
                gap = evaluate([list(recipe)])[0]
                solved.append((float(gap), recipe))
            beam = sorted(solved, key=lambda z: (-z[0], z[1]))[:3]
            if k in (2, 4, 8):
                margin, best = beam[0]
                row = {"weights": [[wrow, int(c), int(dv)] for c, dv in best], "bytes": k,
                       proxy_field: margin, "proposals_in_round": len(pool)}
                row.update(replay(best))
                output["bounded_same_row_combinations"].append(row)
                print(json.dumps(row), flush=True)
    if o.shrink_beam_from:
        from itertools import product

        if not o.isolated_screen:
            raise ValueError("A shrink search requires the routed singleton cutoff")
        given = json.loads(Path(o.shrink_beam_from).read_text())
        seeds = [t for t in given.get("bounded_same_row_combinations", []) if t["bytes"] == 2 and not t["target_top10"]]
        if len(seeds) != 1 or {w[0] for w in seeds[0]["weights"]} != {wrow}:
            raise ValueError("Need one previously successful two-byte recipe on the same row")
        col1, col2 = (w[1] for w in seeds[0]["weights"])
        steps = [w[2] for w in seeds[0]["weights"]]
        signs = [1 if v > 0 else -1 for v in steps]
        max1, max2 = map(abs, steps)
        scored = {}
        def probe(points):
            for a, b in points:
                if (a, b) not in scored:
                    recipe = [(col1, signs[0]*a), (col2, signs[1]*b)]
                    scored[a, b] = float(evaluate([recipe])[0])
        probe(product(sorted(set(range(0, max1+1, 8)) | {max1}), sorted(set(range(0, max2+1, 8)) | {max2})))
        coarse = len(scored)
        key = lambda ab: (sum(ab), scored[ab], ab)
        options = sorted((ab for ab in scored if scored[ab] > 0), key=key)[:3]
        for a, b in options:
            probe(product(range(max(0, a-7), min(max1, a+7)+1), range(max(0, b-7), min(max2, b+7)+1)))
        selected = sorted((ab for ab in scored if scored[ab] > 0), key=key)[:3]
        output["shrink_search"] = {"source": Path(o.shrink_beam_from).name, "coarse_grid_points": coarse,
                                   "total_points": len(scored), "seed_total_absolute_steps": max1+max2,
                                   "selection": "minimum total absolute step among tested positive margins, tie broken by least excess margin"}
        output["bounded_shrink_combinations"] = []
        for a, b in selected:
            recipe = [(c, v) for c, v in [(col1, signs[0]*a), (col2, signs[1]*b)] if v != 0]
            row = {"weights": [[wrow, c, v] for c, v in recipe], "bytes": len(recipe),
                   proxy_field: scored[a, b], "total_absolute_steps": a+b}
            row.update(replay(recipe))
            output["bounded_shrink_combinations"].append(row)
            print(json.dumps(row), flush=True)

    if o.dose_from:
        if not o.isolated_screen:
            raise ValueError("A dose search requires the aligned singleton cutoff")
        given = json.loads(Path(o.dose_from).read_text())
        matches = [t for t in given["physical"] if t["target_top10"] != o.demote]
        row, col = matches[0]["parameter"]
        if row != wrow:
            raise ValueError("Dose sweep source uses a different row")
        old = int(table[wrow, col])
        requested = list(range(-old, 256-old))
        outcomes = list(zip(requested, evaluate([(col, d) for d in requested])))
        positive = [(d, float(m)) for d, m in outcomes if m > 0]
        output["dose_sweep"] = {"source": Path(o.dose_from).name, "stored_byte_before": old, "parameter": [wrow, col],
                                "number_of_stored_values_checked": len(outcomes),
                                "passing_steps": sorted(d for d, _ in positive),
                                "best_absolute_steps": []}
        for dv, margin in sorted(positive, key=lambda x: (abs(x[0]), x[1], x[0]))[:3]:
            result = {"parameter": [wrow, col], "stored_integer_step": dv, proxy_field: margin}
            result.update(replay([(col, dv)]))
            output["dose_sweep"]["best_absolute_steps"].append(result)
            print(json.dumps(result), flush=True)
    if o.coordinate_control:
        if not o.isolated_screen:
            raise ValueError("Coordinate census requires the aligned score path")
        output["coordinate_control"] = []
        for magnitude in o.coordinate_control:
            signs = [(c, sign*magnitude) for c in range(width) for sign in (-1,1)
                     if 0 <= int(table[wrow,c])+sign*magnitude <= 255]
            margins = evaluate(signs)
            winners = [(float(v), c, step) for v,(c,step) in zip(margins,signs) if v>0]
            proof=[]
            for margin,c,step in sorted(winners,reverse=True)[:2]:
                proof.append({"parameter":[wrow,c],"stored_integer_step":step,proxy_field:margin,**replay([(c,step)])})
            output["coordinate_control"].append({"absolute_step":magnitude,"legal_signed_coordinates":len(signs),
                   "passing_signed_coordinates":len(winners),"passing_distinct_columns":len({v[1] for v in winners}),
                   "maximum_fitted_margin":float(np.max(margins)),"replayed_winners":proof})
    if o.float_from:
        from reranker_float_control import compare

        if not o.isolated_screen or not o.demote:
            raise ValueError("Float control requires the aligned quantized demotion baseline")
        dose = json.loads(o.float_from.read_text())["dose_sweep"]
        row, col = dose["parameter"]
        if row != wrow:
            raise ValueError("Float control refers to a different token row")
        output["float_control"] = compare(o, pairs, at, tokenizer, scale, int(table[wrow,col]), col, wrow, evaluate)
    if o.float_search:
        from reranker_float_search import run as float_search
        if not (o.demote or o.wands_promote) or not o.document_row:
            raise ValueError("Float search requires a selected product-token target")
        if readers != 0:
            output["float_search"] = {"skip":"No strict locality on the proposed product row; other pairs read it"}
        else:
            output["float_search"] = float_search(o, pairs, at, tokenizer, wrow, [rel[i].get(int(j),-1) for j in retrieved])
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-reranker-token-edit.json"))
    p.add_argument("--proposals", type=int, default=16)
    p.add_argument("--physical", type=int, default=4)
    p.add_argument("--beam", action="store_true")
    p.add_argument("--cap", type=int, default=96)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--document-row", action="store_true")
    p.add_argument("--row-index", type=int, default=0)
    p.add_argument("--demote", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--replay-weights-from", type=Path)
    p.add_argument("--guard-replay-keys", action="append")
    p.add_argument("--isolate-row-readers", action="store_true")
    p.add_argument("--catalog-guard", action="store_true")
    p.add_argument("--near-index", type=int, choices=range(7))
    p.add_argument("--wands-index", type=int, choices=range(8))
    p.add_argument("--wands-enriched", action="store_true")
    p.add_argument("--wands-promote", action="store_true")
    p.add_argument("--wands-promotion-limit", type=int, choices=[40,100], default=40)
    p.add_argument("--wands-promote-partial", action="store_true")
    p.add_argument("--scoped-pair", action="store_true")
    p.add_argument("--initial-step", type=int, default=8)
    p.add_argument("--isolated-screen", action="store_true")
    p.add_argument("--shrink-beam-from", type=Path)
    p.add_argument("--dose-from", type=Path)
    p.add_argument("--coordinate-control", type=int, choices=range(1,256), action="append")
    p.add_argument("--float-from", type=Path)
    p.add_argument("--float-steps", type=int, action="append")
    p.add_argument("--float-search", action="store_true")
    p.add_argument("--float-beam", action="store_true")
    p.add_argument("--float-beam-max", type=int, default=8, choices=[8,12,16])
    p.add_argument("--float-prune-from", type=Path)
    p.add_argument("--screen-token-limit", type=int, choices=[96,128], default=128)
    run(p.parse_args())
