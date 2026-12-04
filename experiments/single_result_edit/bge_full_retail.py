"""Audit the mined BGE one-bias repairs on the full disjoint ESCI test corpus of queries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from run import physical_beta, raw_vectors, top500, unit
from semantic_relevance import SHA256, normalized_query


def unique_test(cache, wands):
    import pyarrow.parquet as pq

    file = cache / "esci" / "examples.parquet"
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256["examples"]:
            raise ValueError("ESCI examples digest mismatch")
    rows = pq.read_table(file, columns=["query", "split"],
                         filters=[("product_locale", "=", "us"), ("small_version", "=", 1)])
    fit, test = set(), {}
    for s, split in zip(rows["query"].to_pylist(), rows["split"].to_pylist()):
        k = normalized_query(s)
        if split == "train":
            fit.add(k)
        else:
            test[k] = s
    blocked = fit | {normalized_query(s) for s in wands}
    return [test[k] for k in sorted(set(test) - blocked)], len(test), len(set(test) & blocked)


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, tokens = setup(o, cfg)
    d = unit(code(d, 31).astype(np.float32))
    source_path = Path(__file__).with_name("guard-scaling-bge-physical.json")
    history = json.loads(source_path.read_text())
    patches = history["physical"]
    if o.only_first:
        patches = patches[:1]
    audit, existing, blocked = unique_test(o.cache, q)
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def run_tokens(model):
        return code(raw_vectors(model, tk, cfg, audit, o.threads), 31)

    base = run_tokens(str(ckpt))
    out = {"catalog": "WANDS", "items": len(d), "source_unique_us_test_queries": existing,
           "excluded_overlap_with_wands_or_esci_train": blocked, "queries": len(audit),
           "scope": "Frozen guard-selected patches; no test queries used for selection. This full test set contains previously reported ESCI test slices.",
           "results": []}
    for patch in patches:
        net = onnx.load(str(ckpt))
        physical_beta(net, patch["coordinate"], patch["bias_delta"])
        after = run_tokens(net.SerializeToString())
        change = np.flatnonzero(np.any(base != after, axis=1))
        add, orders = [], 0
        for k in range(0, len(change), 128):
            ids = change[k:k + 128]
            a = top500(unit(base[ids].astype(np.float32)) @ d.T)
            b = top500(unit(after[ids].astype(np.float32)) @ d.T)
            add.extend(len(set(y) - set(x)) for x, y in zip(a, b))
            orders += int(np.any(a != b, axis=1).sum())
        ret = {"parameter_coordinate": patch["coordinate"], "unchanged_code_rows": len(audit) - len(change),
               "changed_top500_sets": int(np.count_nonzero(add)), "changed_top500_orders": orders,
               "total_candidate_replacements": sum(add), "max_replacements_in_one_query": max(add, default=0)}
        out["results"].append(ret)
        print(json.dumps(ret), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/bge-full-retail.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only-first", action="store_true")
    run(p.parse_args())
