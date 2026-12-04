"""Probe whether mined one-weight repairs transfer to simple query reformulations."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from run import physical_beta, rank, raw_vectors, stable_top, unit
from wands_transfer import data


def variants(s):
    return {"original": s, "upper": s.upper(), "outer_space": "  " + s + "  ",
            "question_mark": s + "?", "find_prefix": "find " + s, "show_me_prefix": "show me " + s,
            "looking_for_prefix": "looking for " + s, "please_suffix": s + " please",
            "options_suffix": s + " options", "shopping_for_prefix": "shopping for " + s}


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, tokens = setup(o, cfg)
    rel = data(o.cache)[3]
    index = unit(code(d, 31).astype(np.float32))
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def emb(p, queries):
        return code(raw_vectors(p, tk, cfg, queries, o.threads), 31)

    original = emb(str(ckpt), q)
    source = json.loads(Path(__file__).with_name("guard-scaling-bge-physical.json").read_text())
    out = {"scope": "Heuristic wording changes on the same public WANDS request; no new relevance judgments assumed.",
           "patches": []}
    for p in source["physical"]:
        net = onnx.load(str(ckpt))
        physical_beta(net, p["coordinate"], p["bias_delta"])
        proto = net.SerializeToString()
        edited = emb(proto, q)
        [i] = np.flatnonzero(np.any(original != edited, axis=1))
        before = stable_top(original[i].astype(np.float32) @ index.T, 500)
        after = stable_top(edited[i].astype(np.float32) @ index.T, 500)
        wanted = sorted(j for j in set(after) - set(before) if rel[i].get(j) == 3)
        qv = variants(q[i])
        tokens0 = tk.encode(cfg["query_prefix"] + q[i]).ids
        a = emb(str(ckpt), list(qv.values()))
        b = emb(proto, list(qv.values()))
        rows = {}
        for (kind, s), x, y in zip(qv.items(), a, b):
            xs, ys = unit(x[None, :].astype(np.float32))[0] @ index.T, unit(y[None, :].astype(np.float32))[0] @ index.T
            ranks = [[rank(xs, j), rank(ys, j)] for j in wanted]
            rows[kind] = {"same_token_ids_as_original": tk.encode(cfg["query_prefix"] + s).ids == tokens0,
                          "query_code_changed": bool(np.any(x != y)),
                          "nominated_item_ranks": ranks,
                          "nominated_new_admissions": sum(m > 500 and n <= 500 for m, n in ranks)}
        out["patches"].append({"parameter_coordinate": p["coordinate"], "reformulations": rows})
        print(p["coordinate"], json.dumps(rows), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/mined-patch-reformulations.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
