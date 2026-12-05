"""Replay two known local retrieval repairs through the same frozen cross-encoder."""
import argparse
import json
from pathlib import Path

import numpy as np

from quantized_event_map import score_counts
from run import raw_vectors, rank, stable_top, unit
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as infer_reranker


def summary(order, target, rel):
    ys = np.array([rel.get(int(j), -1) for j in order[:10]])
    nz = 1 / np.log2(np.arange(2, 12))
    gains = {3: 3., 2: 1.}
    top = np.array([gains.get(int(v), 0) for v in ys])
    ideal = sorted((gains.get(v, 0) for v in rel.values()), reverse=True)[:10]
    ideal_score = float(np.dot(ideal, nz[:len(ideal)]))
    rank_i = np.flatnonzero(order == target)
    return {"target_reranked_rank": int(rank_i[0] + 1) if len(rank_i) else None,
            "Exact_top10": int(np.sum(ys == 3)), "known_Irrelevant_top10": int(np.sum(ys == 0)),
            "judged_ndcg10": float(top @ nz) / ideal_score if ideal_score else 0.}


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "e5", "esci"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, texts, docs, rel, _ = esci_inputs(o, cfg)
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    ranker, tok = assets(o.cache)
    scope = {"catalog": len(docs), "batching_controls": ["score_union_once", "rerank_lists_separately"], "cases": []}
    for name, idx in [("token-embedding-esci-both-sides-buffered.json", 0), ("token-embedding-esci-deep-both-sides.json", 1)]:
        case = json.loads(Path(__file__).with_name(name).read_text())["targets"][idx]
        edit = case["physical"][0]
        token, col = edit["token_row_and_coordinate"]
        [i] = np.flatnonzero([token in tk.encode(cfg["query_prefix"] + s).ids for s in q])
        model = onnx.load(str(ckpt))
        wp = next(p for p in model.graph.initializer if p.name == WORD)
        w = onnx.numpy_helper.to_array(wp).copy()
        w[token, col] += np.float32(edit["stored_delta"])
        wp.CopyFrom(onnx.numpy_helper.from_array(w, WORD))
        a = unit(raw_vectors(str(ckpt), tk, cfg, [q[i]], o.threads))[0] @ docs.T
        b = unit(raw_vectors(model.SerializeToString(), tk, cfg, [q[i]], o.threads))[0] @ docs.T
        item = stable_top(a, case["rank_before"])[-1]
        if rel[i].get(item) != 3:
            raise ValueError("Target reconstruction failed")
        old, new = stable_top(a, 500), stable_top(b, 500)
        union = np.union1d(old, new)

        def reranker(ids):
            scores, _ = infer_reranker([(q[i], texts[j]) for j in ids], ranker, tok, o.threads, want_hidden=False)
            return scores

        y = reranker(union)
        r0 = old[np.argsort(-y[np.searchsorted(union, old)], kind="stable")]
        r1 = new[np.argsort(-y[np.searchsorted(union, new)], kind="stable")]
        indep0, indep1 = reranker(old), reranker(new)
        q0, q1 = old[np.argsort(-indep0, kind="stable")], new[np.argsort(-indep1, kind="stable")]
        common = np.intersect1d(old, new)
        left = {j: k for k, j in enumerate(old)}
        right = {j: k for k, j in enumerate(new)}
        result = {"retrieval_before": rank(a, item), "retrieval_after": rank(b, item),
                  "retrieval_moves": score_counts(old, new, rel[i]),
                  "fixed_union_scores": {"before": summary(r0, item, rel[i]), "after": summary(r1, item, rel[i])},
                  "independent_batches": {"before": summary(q0, item, rel[i]), "after": summary(q1, item, rel[i]),
                                          "common_scores_changed": sum(float(indep0[left[j]]) != float(indep1[right[j]]) for j in common)}}
        if o.head_override:
            # Exact known-pair score override after candidate admission. This
            # is not a model-parameter edit and does not discover useful pairs.
            score = y[np.searchsorted(union, new)].copy()
            at = int(np.flatnonzero(new == item)[0])
            kth = int(stable_top(score, 10)[-1])
            before_head = score.copy()
            if rank(score, at) > 10:
                score[at] = np.nextafter(score[kth], np.float32(np.inf))
            head = new[stable_top(score, len(new))]
            outside = np.arange(len(new)) != at
            result["exact_head_pair_override"] = {"other_scores_changed": int(np.count_nonzero(score[outside] != before_head[outside])),
                                                  "target_logit_delta": float(score[at] - before_head[at]),
                                                  "top10_membership_changes": len(set(head[:10]) - set(r1[:10])),
                                                  "after": summary(head, item, rel[i])}
        print(json.dumps(result), flush=True)
        scope["cases"].append(result)
    o.out.write_text(json.dumps(scope, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-token-rerank.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--head-override", action="store_true")
    run(p.parse_args())
