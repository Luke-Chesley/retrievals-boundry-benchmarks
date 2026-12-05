"""Audit title-index eligibility for a BGE rare word-table repair."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from run import drift, rank, raw_vectors, stable_top, top500, unit
from token_embedding_edit import WORD
from wands_transfer import data


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    cfg_doc = dict(cfg, query_prefix=cfg["doc_prefix"])
    q, d, _, max_tokens = setup(o, cfg)
    _, documents, _, labels, _, _ = data(o.cache)
    folder = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = folder / "model.onnx"
    tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tk.enable_truncation(max_length=max_tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    a = json.loads(Path(__file__).with_name(o.source).read_text())["targets"][0]
    p = a["physical"][0]
    token, col = p["token_row_and_coordinate"]
    readers = []
    for k in range(0, len(documents), 256):
        tok = tk.encode_batch([cfg_doc["query_prefix"] + s for s in documents[k:k + 256]])
        readers.extend(k + i for i, t in enumerate(tok) if token in t.ids)
    result = {"source": o.source, "title_index_documents": len(documents), "documents_reading_edited_token_row": len(readers),
              "structural_query_only_scope_extends_to_this_title_index": not bool(readers)}
    if readers:
        [i] = np.flatnonzero([token in tk.encode(cfg["query_prefix"] + s).ids for s in q])
        model = onnx.load(str(ckpt))
        w = next(v for v in model.graph.initializer if v.name == WORD)
        w0 = onnx.numpy_helper.to_array(w).copy()
        w0[token, col] += np.float32(p["stored_delta"])
        w.CopyFrom(onnx.numpy_helper.from_array(w0, WORD))
        proto = model.SerializeToString()
        # Compare like-for-like re-encoding, not cached-versus-fresh padding.
        titles = [documents[j] for j in readers]
        control_d, edited_d = d.copy(), d.copy()
        control_d[readers] = unit(raw_vectors(str(ckpt), tk, cfg_doc, titles, o.threads))
        edited_d[readers] = unit(raw_vectors(proto, tk, cfg_doc, titles, o.threads))
        base = unit(raw_vectors(str(ckpt), tk, cfg, q, o.threads)) @ d.T
        t = int(stable_top(base[i], 520)[a["rank_before"] - 1])
        if labels[i].get(t) != 3:
            raise ValueError("Baseline judged target not found")
        edited_q = unit(raw_vectors(proto, tk, cfg, q, o.threads))
        s0, s1 = edited_q @ control_d.T, edited_q @ edited_d.T
        g = np.flatnonzero(np.arange(len(q)) != i)
        result.update({"target_rank_fixed_query_patch": rank(s0[i], t), "target_rank_both_encoders_edited": rank(s1[i], t),
                       "additional_reindex_drift": drift(s0, s1, top500(s0), top500(s1), g)})
    print(json.dumps(result), flush=True)
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--source", default="token-embedding-bge-rare.json")
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-bge-reindex.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
