"""Count and replay every retail test query that reads an edited E5 token row."""
import argparse
import json
from pathlib import Path

import numpy as np

from bge_full_retail import unique_test
from model_crossover import setup
from run import raw_vectors, top500, unit
from semantic_relevance import normalized_query, sample
from token_two_sided_eligibility import esci_inputs
from token_embedding_edit import WORD
from wands_transfer import data, wands_embeddings


def run(o):
    if o.model == "minilm" and o.dataset != "esci":
        raise ValueError("MiniLM item vectors are configured for ESCI only")
    import onnx
    from tokenizers import Tokenizer

    cfg = json.loads(Path("models.json").read_text())[o.model]
    if o.dataset == "esci":
        q, products, d, _, _ = esci_inputs(o, cfg)
        fitted, _, _ = sample(o.cache, 32, 32, 1074, test_offset=4000)
        seen = {normalized_query(s) for s in q}
        selected = []
        for s in fitted["test"]["titles"]:
            key = normalized_query(s)
            if key not in seen:
                seen.add(key)
                selected.append(s)
                if len(selected) == 1024:
                    break
        blocked = q + selected
    else:
        q, products, _, _, _, _ = data(o.cache)
        if o.model == "bge":
            _, d, _, _ = setup(o, cfg)
        else:
            _, d = wands_embeddings(o.cache, q, products, o.threads)
        blocked = q
    audit, total, duplicates = unique_test(o.cache, blocked)
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128 if o.dataset == "esci" else 64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    token_lists = []
    for start in range(0, len(audit), 256):
        token_lists.extend(set(t.ids) for t in tk.encode_batch([cfg["query_prefix"] + q for q in audit[start:start + 256]]))
    doc_ids = None
    if o.dataset == "esci":
        from collections import Counter
        doc_ids = Counter()
        for start in range(0, len(products), 256):
            rows = tk.encode_batch([cfg["doc_prefix"] + title for title in products[start:start + 256]])
            for row in rows:
                doc_ids.update(set(row.ids))
    out = {"catalog": "fixed sampled ESCI" if o.dataset == "esci" else "fixed WANDS", "external_queries": len(audit), "official_test_size": total,
           "excluded_overlaps": duplicates, "cases": [],
           "scope": "Only token-bearing queries require re-encoding: other input token IDs cannot read the edited row."}
    if o.model != "e5":
        out["model"] = o.model
    for name in o.source or ("token-embedding-edit.json", "token-embedding-rare-target.json"):
        findings = json.loads(Path(__file__).with_name(name).read_text())
        targets=findings.get("targets")
        if targets is None:
            joint=findings.get("physical")
            targets=[]
            if joint and "targets" in joint:
                first=joint["targets"][0]
                targets=[{"rank_before":first["rank_before"],
                          "physical":[{"token_row_and_coordinate":joint["coordinate"],
                                       "stored_delta":joint["stored_delta"],"rank_after":first["rank_after"]}]}]
        for t in targets:
            for x in t["physical"]:
                row, col = x["token_row_and_coordinate"]
                text = [s for s, tokens in zip(audit, token_lists) if row in tokens]
                scores_changed = membership_changed = full_order_changed = head_order_changed = 0
                changes = []
                if text:
                    patched = onnx.load(str(ckpt))
                    w = next(a for a in patched.graph.initializer if a.name == WORD)
                    table = onnx.numpy_helper.to_array(w).copy()
                    table[row, col] += np.float32(x["stored_delta"])
                    if "additional_stored_edit" in x:
                        add = x["additional_stored_edit"]
                        ar, ac = add["token_row_and_coordinate"]
                        if ar != row:
                            raise ValueError("Reader census expects both edited scalars in the same row")
                        table[ar, ac] += np.float32(add["stored_delta"])
                    w.CopyFrom(onnx.numpy_helper.from_array(table, WORD))
                    r0 = unit(raw_vectors(str(ckpt), tk, cfg, text, o.threads)) @ d.T
                    r1 = unit(raw_vectors(patched.SerializeToString(), tk, cfg, text, o.threads)) @ d.T
                    s0, s1 = top500(r0), top500(r1)
                    scores_changed = int(np.any(r0 != r1, axis=1).sum())
                    changes = [len(a) - len(set(a) & set(b)) for a, b in zip(s0, s1)]
                    membership_changed = sum(k > 0 for k in changes)
                    full_order_changed = int(np.any(s0 != s1, axis=1).sum())
                    head_order_changed = int(np.any(s0[:, :10] != s1[:, :10], axis=1).sum())
                r = {"recipe": name, "target_rank_before": t["rank_before"], "target_rank_after": x["rank_after"],
                     "token_row_and_coordinate": [row, col], "queries_reading_row": len(text),
                     "rows_with_changed_scores": scores_changed, "top500_memberships_changed": membership_changed}
                if o.membership_histogram:
                    from collections import Counter
                    r["replacements_over_changed_queries"] = dict(sorted(Counter(k for k in changes if k).items()))
                    r["total_off_target_candidate_replacements"] = sum(changes)
                if doc_ids is not None:
                    r["titles_reading_row"] = doc_ids[row]
                    r["top500_orders_changed"] = full_order_changed
                    r["top10_orders_changed"] = head_order_changed
                print(json.dumps(r), flush=True)
                out["cases"].append(r)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", choices=["e5", "bge", "minilm"], default="e5")
    p.add_argument("--dataset", choices=["wands", "esci"], default="wands")
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-full-retail.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--membership-histogram", action="store_true")
    run(p.parse_args())
