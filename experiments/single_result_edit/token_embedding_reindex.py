"""What happens if the same word-table edit is also used to reindex items?"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import drift, make_target, rank, raw_vectors, top500, unit
from token_embedding_edit import WORD
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, documents, _, rel, _, _ = data(o.cache)
    _, doc = wands_embeddings(o.cache, q, documents, o.threads)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    cfg_doc = dict(cfg, query_prefix=cfg["doc_prefix"])
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    base_q = unit(raw_vectors(str(ckpt), tk, cfg, q, o.threads))
    p = json.loads(Path(__file__).with_name("token-embedding-edit.json").read_text())
    design = sorted((i for i, s in enumerate(q) if not held_out(s)),
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    selected, used = [], set()
    for lo, hi in ((501, 520), (555, 590)):
        t = make_target(base_q, doc, design[32:], rel, lo, hi, used)
        if t:
            selected.append(t)
            used.add(t[1])
    out = {"WANDS_query_count": len(q), "WANDS_documents": len(doc), "control": "Matching unedited re-encode of exactly the same token-bearing products.", "targets": []}
    for saved, (before, i, j) in zip(p["targets"], selected):
        if not saved["physical"]:
            continue
        a = saved["physical"][0]
        token, coordinate = a["token_row_and_coordinate"]
        mask = []
        for start in range(0, len(documents), 512):
            part = tk.encode_batch([cfg["doc_prefix"] + d for d in documents[start:start + 512]])
            mask.extend(token in t.ids for t in part)
        changed = np.flatnonzero(mask)
        if not len(changed):
            print("no token-bearing products", before, flush=True)
            continue
        net = onnx.load(str(ckpt))
        p0 = next(x for x in net.graph.initializer if x.name == WORD)
        weights = onnx.numpy_helper.to_array(p0).copy()
        weights[token, coordinate] += np.float32(a["stored_delta"])
        p0.CopyFrom(onnx.numpy_helper.from_array(weights, WORD))
        graph = net.SerializeToString()
        q1 = unit(raw_vectors(graph, tk, cfg, q, o.threads))
        control, reindexed = doc.copy(), doc.copy()
        texts = [documents[x] for x in changed]
        control[changed] = unit(raw_vectors(str(ckpt), tk, cfg_doc, texts, o.threads))
        reindexed[changed] = unit(raw_vectors(graph, tk, cfg_doc, texts, o.threads))
        s0, s1, s2 = base_q @ control.T, q1 @ control.T, q1 @ reindexed.T
        r0, r1, r2 = top500(s0), top500(s1), top500(s2)
        keep = np.flatnonzero(np.arange(len(q)) != i)
        entry = {"matched_baseline_target_rank": rank(s0[i], j), "query_only_target_rank": rank(s1[i], j),
                 "both_encoders_target_rank": rank(s2[i], j), "token_bearing_documents_reencoded": len(changed),
                 "query_only_collateral": drift(s0, s1, r0, r1, keep),
                 "additional_collateral_from_reindexing": drift(s1, s2, r1, r2, keep)}
        out["targets"].append(entry)
        print(json.dumps(entry), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-reindex.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
