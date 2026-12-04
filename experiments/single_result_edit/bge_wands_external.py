"""Transfer frozen BGE WANDS edits to disjoint public retail query strings."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from run import physical_beta, raw_vectors, top500, unit
from semantic_relevance import normalized_query, sample


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, d, _, tokens = setup(o, cfg)
    history = json.loads(Path(__file__).with_name("crossover-bge-wands-6-transfer.json").read_text())
    edits = [t for t in history["trials"] if "physical" in t]
    data, _, _ = sample(o.cache, 32, 32, o.maximum + 70, test_offset=1650)
    original_keys = {normalized_query(s) for s in q}
    ex = []
    for s in data["test"]["titles"]:
        key = normalized_query(s)
        if key not in original_keys:
            original_keys.add(key)
            ex.append(s)
    ex = ex[:o.maximum]
    if len(ex) != o.maximum:
        raise ValueError(f"Insufficient disjoint ESCI queries: {len(ex)}")
    dcode = unit(code(d, 31).astype(np.float32))
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def encoded(graph):
        return code(raw_vectors(graph, tk, cfg, ex, o.threads), 31)

    base = encoded(str(ckpt))
    out = {"scope": "WANDS-selected one-bias edits, fixed 6-bit WANDS index, disjoint normalized ESCI retail strings, no tuning.",
           "d": len(d), "n": len(ex), "results": []}
    for t in edits:
        net = onnx.load(str(ckpt))
        patch = t["physical"]
        physical_beta(net, patch["bias_coordinate"], patch["delta"])
        updated = encoded(net.SerializeToString())
        changed = np.flatnonzero(np.any(updated != base, axis=1))
        if len(changed):
            a = unit(base[changed].astype(np.float32)) @ dcode.T
            b = unit(updated[changed].astype(np.float32)) @ dcode.T
            r0, r1 = top500(a), top500(b)
            orders = int(np.any(r0 != r1, axis=1).sum())
            sets = sum(set(x) != set(y) for x, y in zip(r0, r1))
        else:
            orders = sets = 0
        result = {"wands_target_before": t["rank_before"], "wands_target_after": patch["rank_after"],
                  "unchanged_external_code_rows": len(ex) - len(changed),
                  "changed_external_top500_membership": sets, "changed_external_top500_order": orders}
        out["results"].append(result)
        print(json.dumps(result), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/bge-wands-external.json"))
    p.add_argument("--maximum", type=int, default=2000)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
