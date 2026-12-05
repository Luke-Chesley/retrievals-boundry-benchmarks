"""Count potential vocabulary-row edits that neither guard queries nor titles read."""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

from model_crossover import setup
from run import raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, held_out


def esci_inputs(o, cfg):
    other = Path(__file__).resolve().parents[1] / "quantized_weight_edit" / "run.py"
    spec = importlib.util.spec_from_file_location("retail_quantized_weight_edit", other)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = argparse.Namespace(cache=o.cache, model=o.model, threads=o.threads,
                                esci_fit=getattr(o,"esci_fit",512), esci_val=getattr(o,"esci_val",96),
                                esci_test=getattr(o,"esci_test",256), esci_offset=getattr(o,"esci_offset",6750))
    q, d, rel, group = module.esci_catalog(config, cfg)
    _, docs, _ = sample(o.cache, config.esci_fit, config.esci_val, config.esci_test, test_offset=config.esci_offset)
    return q, docs, d, rel, group


def run(o):
    from tokenizers import Tokenizer

    cfg = json.loads(Path("models.json").read_text())[o.model]
    if o.dataset == "esci":
        q, docs, d, rel, group = esci_inputs(o, cfg)
        length = 128
        fit_queries = set(group["fit"])
    else:
        q, d, _, length = setup(o, cfg)
        _, docs, _, rel, _, _ = data(o.cache)
        fit_queries = {i for i, s in enumerate(q) if not held_out(s)}
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=length)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    prefix = set(tk.encode(cfg["query_prefix"]).ids)
    if o.dataset == "esci":
        fit, _, _ = sample(o.cache, 32, 32, o.extra + 50, test_offset=4000)
        extra_titles = fit["test"]["titles"]
    else:
        fit, _, _ = sample(o.cache, o.extra + 50, 32, 32)
        extra_titles = fit["fit"]["titles"]
    have = {normalized_query(s) for s in q}
    extra = []
    for s in extra_titles:
        k = normalized_query(s)
        if k not in have:
            extra.append(s)
            have.add(k)
            if len(extra) == o.extra:
                break

    def ids(texts, lead):
        elements = []
        for i in range(0, len(texts), 256):
            elements.extend(set(x.ids) for x in tk.encode_batch([lead + s for s in texts[i:i + 256]]))
        return elements

    query_ids = ids(q + extra, cfg["query_prefix"])
    load = Counter(j for row in query_ids for j in row)
    doc_present = set().union(*ids(docs, cfg["doc_prefix"]))
    raw = raw_vectors(str(f / "model.onnx"), tk, cfg, q, o.threads)
    s = unit(raw) @ d.T
    eligible = [(501, 520), (521, 600), (601, 2000)]
    results = []
    for lo, hi in eligible:
        counts = {"rank_band": [lo, hi], "fit_queries_with_a_judged_miss": 0, "fit_with_document_absent_token": 0,
                  "fit_with_token_absent_from_guards": 0, "fit_with_token_absent_on_both_sides": 0}
        for i, text in enumerate(q):
            if i not in fit_queries:
                continue
            items = stable_top(s[i], hi)[lo - 1:hi]
            if not any(rel[i].get(j) == 3 for j in items):
                continue
            tokens = query_ids[i] - prefix
            query_absent = {j for j in tokens if load[j] == 1}
            doc_absent = tokens - doc_present
            counts["fit_queries_with_a_judged_miss"] += 1
            counts["fit_with_document_absent_token"] += bool(doc_absent)
            counts["fit_with_token_absent_from_guards"] += bool(query_absent)
            counts["fit_with_token_absent_on_both_sides"] += bool(query_absent & doc_absent)
        print(json.dumps(counts), flush=True)
        results.append(counts)
    result = {"encoder": o.model, "extra_guards": len(extra), "documents": len(d), "selection_scope": "Eligibility before computing any parameter perturbation.",
              "rank_bands": results}
    if o.dataset == "wands":
        result["wands_queries"] = len(q)
    else:
        result.update({"dataset": o.dataset, "benchmark_queries": len(q)})
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", choices=["e5", "bge"], required=True)
    p.add_argument("--dataset", choices=["wands", "esci"], default="wands")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra", type=int, default=1024)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
