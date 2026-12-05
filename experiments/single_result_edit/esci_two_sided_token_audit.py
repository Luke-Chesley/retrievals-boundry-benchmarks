"""Audit both routes and fresh retail exposure for the ESCI word-weight edit."""
import argparse
import json
from pathlib import Path

import numpy as np

from bge_full_retail import unique_test
from quantized_event_map import score_counts
from run import rank, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())[o.model]
    cfg_doc = dict(cfg, query_prefix=cfg["doc_prefix"])
    q, titles, docs, rel, _ = esci_inputs(o, cfg)
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def seen_token(strings, lead, token):
        matches = []
        for n in range(0, len(strings), 256):
            tok = tk.encode_batch([lead + s for s in strings[n:n + 256]])
            matches.extend(n + i for i, e in enumerate(tok) if token in e.ids)
        return matches

    a = json.loads(Path(__file__).with_name(o.source).read_text())["targets"][o.target_index]
    p = a["physical"][0]
    token, col = p["token_row_and_coordinate"]
    [i] = seen_token(q, cfg["query_prefix"], token)
    net = onnx.load(str(ckpt))
    w = next(t for t in net.graph.initializer if t.name == WORD)
    table = onnx.numpy_helper.to_array(w).copy()
    table[token, col] += np.float32(p["stored_delta"])
    w.CopyFrom(onnx.numpy_helper.from_array(table, WORD))
    saved = net.SerializeToString()
    a0 = unit(raw_vectors(str(ckpt), tk, cfg, [q[i]], o.threads))[0] @ docs.T
    a1 = unit(raw_vectors(saved, tk, cfg, [q[i]], o.threads))[0] @ docs.T
    target = int(stable_top(a0, max(520, a["rank_before"]))[a["rank_before"] - 1])
    if rel[i].get(target) != 3:
        raise ValueError("Target judged Exact reconstruction failed")
    fit, _, _ = sample(o.cache, 32, 32, 1074, test_offset=4000)
    used = {normalized_query(x) for x in q}
    added = []
    for x in fit["test"]["titles"]:
        key = normalized_query(x)
        if key not in used:
            used.add(key)
            added.append(x)
            if len(added) == 1024:
                break
    unexplored, total, removed = unique_test(o.cache, q + added)
    docs_read = seen_token(titles, cfg_doc["query_prefix"], token)
    observed = seen_token(unexplored, cfg["query_prefix"], token)
    changed_lists = changed_orders = 0
    if observed:
        texts = [unexplored[j] for j in observed]
        y0 = top500(unit(raw_vectors(str(ckpt), tk, cfg, texts, o.threads)) @ docs.T)
        y1 = top500(unit(raw_vectors(saved, tk, cfg, texts, o.threads)) @ docs.T)
        changed_lists = sum(set(r) != set(s) for r, s in zip(y0, y1))
        changed_orders = int(np.any(y0 != y1, axis=1).sum())
    # No document can touch the row if absent in the scanned 128-token inputs.
    # A matching physical replay on a fixed sample catches graph/path mistakes.
    chosen = np.random.default_rng(71).choice(len(titles), size=128, replace=False)
    check = [titles[i] for i in chosen]
    d0 = raw_vectors(str(ckpt), tk, cfg_doc, check, o.threads)
    d1 = raw_vectors(saved, tk, cfg_doc, check, o.threads)
    a0_order, a1_order = stable_top(a0, 500), stable_top(a1, 500)
    common = set(a0_order) & set(a1_order)
    order0 = [j for j in a0_order if j in common]
    order1 = [j for j in a1_order if j in common]
    output = {"source": o.source, "parameter": [token, col], "before": rank(a0, target), "after": rank(a1, target),
              "target_candidate_moves": score_counts(stable_top(a0, 500), stable_top(a1, 500), rel[i]),
              "other_target_query_item_scores_changed": int(np.count_nonzero(np.delete(a0 != a1, target))),
              "catalog_titles_checked": len(titles), "titles_with_edited_token": len(docs_read),
              "sampled_title_reencodes": len(check), "sampled_title_embeddings_bitwise_same": int(np.all(d0 == d1, axis=1).sum()),
              "official_test_queries": total, "excluded_train_design_overlaps": removed, "external_queries": len(unexplored),
              "external_queries_reading_row": len(observed), "external_top500_sets_changed": changed_lists,
              "external_top500_orders_changed": changed_orders,
              "target_surviving_candidates_with_changed_relative_positions": sum(int(j != k) for j, k in zip(order0, order1)),
              "scope": "Sampled 17,324-title ESCI catalog, fixed tokenizer; reserved probe is included in full external audit."}
    print(json.dumps(output), flush=True)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--source", default="token-embedding-esci-both-sides-local.json")
    p.add_argument("--target-index", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-two-sided-token-audit.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
