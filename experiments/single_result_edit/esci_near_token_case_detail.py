"""Reconstruct and audit target-candidate churn for the ESCI near-miss census."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from quantized_event_map import score_counts
from run import rank, raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, titles, d, rel, groups = esci_inputs(o, cfg)
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    prefix = cfg["query_prefix"]
    excluded = set(tk.encode(prefix).ids)
    fset, _, _ = sample(o.cache, 32, 32, 1074, test_offset=4000)
    seen = {normalized_query(x) for x in q}
    extra = []
    for x in fset["test"]["titles"]:
        k = normalized_query(x)
        if k not in seen:
            extra.append(x)
            seen.add(k)
            if len(extra) == 1024:
                break
    all_queries = q + extra
    token_ids = [set(tk.encode(prefix + x).ids) - excluded for x in all_queries]
    coverage = Counter(j for row in token_ids for j in row)
    raw = raw_vectors(str(ckpt), tk, cfg, all_queries, o.threads)
    scores = unit(raw[:len(q)]) @ d.T
    census = []
    for i in groups["fit"]:
        if not token_ids[i]:
            continue
        r = stable_top(scores[i], 520)
        for before in range(501, 521):
            item = int(r[before - 1])
            if rel[i].get(item) == 3:
                census.append((min(coverage[k] - 1 for k in token_ids[i]), before, i, item))
                break
    edited = json.loads(Path(__file__).with_name("token-embedding-esci-near-census.json").read_text())["targets"]
    external = json.loads(Path(__file__).with_name("token-embedding-esci-near-census-exposure.json").read_text())
    refs = {tuple(x["token_row_and_coordinate"]): x for x in external["cases"]}
    if o.rerank:
        from verifier_cache import assets, run as infer
        from esci_token_rerank import summary
        ranker, tok = assets(o.cache)
    answers = []
    for (_, before, i, item), saved in zip(sorted(census), edited):
        if before != saved["rank_before"]:
            raise ValueError("Case selection did not reconstruct")
        if not saved["physical"]:
            continue
        p = saved["physical"][0]
        token, col = p["token_row_and_coordinate"]
        if token not in token_ids[i]:
            raise ValueError("Selected row is not read by the reconstructed target")
        net = onnx.load(str(ckpt))
        w = next(a for a in net.graph.initializer if a.name == WORD)
        values = onnx.numpy_helper.to_array(w).copy()
        values[token, col] += np.float32(p["stored_delta"])
        w.CopyFrom(onnx.numpy_helper.from_array(values, WORD))
        base = unit(raw_vectors(str(ckpt), tk, cfg, [q[i]], o.threads))[0] @ d.T
        result = unit(raw_vectors(net.SerializeToString(), tk, cfg, [q[i]], o.threads))[0] @ d.T
        x, y = stable_top(base, 500), stable_top(result, 500)
        ref = refs[(token, col)]
        common = set(x) & set(y)
        old_survivors = [int(j) for j in x if j in common]
        new_survivors = [int(j) for j in y if j in common]
        row = {"parameter": [token, col], "before": rank(base, item), "after": rank(result, item),
               "target_candidate_moves": score_counts(x, y, rel[i]),
               "target_survivors_changed_relative_order_positions": sum(u != v for u,v in zip(old_survivors, new_survivors)),
               "other_scores_changed_inside_target": int(np.count_nonzero(np.delete(base != result, item))),
               "guards_sharing_token": p["other_guards_with_token"], "fresh_queries_sharing_token": ref["queries_reading_row"],
               "fresh_queries_with_changed_top500": ref["top500_memberships_changed"], "titles_sharing_token": ref["titles_reading_row"]}
        if o.rerank:
            union = np.union1d(x, y)
            logits, _ = infer([(q[i], titles[j]) for j in union], ranker, tok, o.threads, want_hidden=False)
            r0 = x[np.argsort(-logits[np.searchsorted(union, x)], kind="stable")]
            r1 = y[np.argsort(-logits[np.searchsorted(union, y)], kind="stable")]
            row["frozen_reranker_union_scores"] = {"before": summary(r0, item, rel[i]), "after": summary(r1, item, rel[i]),
                                                     "served_top10_changed": not np.array_equal(r0[:10], r1[:10])}
        print(json.dumps(row), flush=True)
        answers.append(row)
    o.out.write_text(json.dumps({"scope": "Seven preselected near misses; target replays used standalone query batches, other scopes use the previous exact lexical audits.",
                                 "fresh_query_count": external["external_queries"], "results": answers},
                                 sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-near-token-case-detail.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--rerank", action="store_true")
    run(p.parse_args())
