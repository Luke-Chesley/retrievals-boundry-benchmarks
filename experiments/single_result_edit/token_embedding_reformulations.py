"""Check whether an input-token edit also helps reformulations reading that row."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mined_patch_reformulations import variants
from run import make_target, rank, raw_vectors, unit
from token_embedding_edit import WORD
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, products, _, truth, _, _ = data(o.cache)
    _, docs = wands_embeddings(o.cache, q, products, o.threads)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    base = unit(raw_vectors(str(ckpt), tk, cfg, q, o.threads))
    design = sorted((i for i, x in enumerate(q) if not held_out(x)),
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    cases, used = [], set()
    for lo, hi in ((501, 520), (555, 590)):
        t = make_target(base, docs, design[32:], truth, lo, hi, used)
        if t:
            cases.append(t)
            used.add(t[1])
    registered = json.loads(Path(__file__).with_name(o.source).read_text())
    result = {"scope": "Heuristic reformulations of a public target query, not separately judged. No fitting to these variations.", "targets": []}
    for (before, i, j), t in zip(cases, registered["targets"]):
        if not t["physical"]:
            continue
        a = t["physical"][0]
        token, col = a["token_row_and_coordinate"]
        oset = variants(q[i])
        net = onnx.load(str(ckpt))
        tensor = next(x for x in net.graph.initializer if x.name == WORD)
        w = onnx.numpy_helper.to_array(tensor).copy()
        w[token, col] += np.float32(a["stored_delta"])
        tensor.CopyFrom(onnx.numpy_helper.from_array(w, WORD))
        entries = list(oset.values())
        a0 = raw_vectors(str(ckpt), tk, cfg, entries, o.threads)
        a1 = raw_vectors(net.SerializeToString(), tk, cfg, entries, o.threads)
        s0, s1 = unit(a0) @ docs.T, unit(a1) @ docs.T
        rows = {}
        for k, (form, text) in enumerate(oset.items()):
            rows[form] = {"reads_edited_token": token in tk.encode(cfg["query_prefix"] + text).ids,
                          "target_rank_before": rank(s0[k], j), "target_rank_after": rank(s1[k], j),
                          "embedding_changed": not np.array_equal(a0[k], a1[k])}
        row = {"baseline_target_rank": before, "parameter": [token, col], "variants": rows}
        result["targets"].append(row)
        print(json.dumps(row), flush=True)
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-reformulations.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--source", default="token-embedding-edit.json")
    run(p.parse_args())
