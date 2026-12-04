"""Measure candidate quality and membership drift due to quantization itself."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import dataset
from model_crossover import setup
from precision_sweep import code
from run import raw_vectors, top500, unit
from wands_transfer import data, held_out


def quality(top, truth):
    discounts = 1 / np.log2(2 + np.arange(10))
    all_recall, ndcg = [], []
    for row, labels in zip(top, truth):
        pos = sum(v > 0 for v in labels.values())
        all_recall.append(sum(labels.get(int(j), 0) > 0 for j in row) / max(pos, 1))
        dcg = float(np.dot(discounts, [2**labels.get(int(j), 0) - 1 for j in row[:10]]))
        ideal = sorted(labels.values(), reverse=True)[:10]
        idcg = float(np.dot(discounts[:len(ideal)], [2**v - 1 for v in ideal]))
        ndcg.append(dcg / idcg if idcg else 0.)
    return np.array(all_recall), np.array(ndcg)


def run(o):
    from tokenizers import Tokenizer

    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, d, _, tokens = setup(o, cfg)
    if o.dataset == "wands":
        qr, _, _, r, _, _ = data(o.cache)
        ids = [i for i, s in enumerate(qr) if held_out(s) and any(y == 3 for y in r[i].values())]
        query = [q[i] for i in ids]
        truth = [{j: int(y == 3) for j, y in r[i].items()} for i in ids]
        relevance = "WANDS judged Exact only"
    else:
        doc_ids, _, _, _, test, _ = dataset(o.cache, "fiqa")
        order = sorted(test)
        query = q[-len(order):]
        idmap = {s: j for j, s in enumerate(doc_ids)}
        truth = [{idmap[s]: int(y) for s, y in test[k].items() if s in idmap} for k in order]
        relevance = "FiQA official positive judgments"
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    raw = raw_vectors(str(f / "model.onnx"), tk, cfg, query, o.threads)
    original = top500(unit(raw) @ d.T)
    orc, ond = quality(original, truth)
    rng = np.random.default_rng(90)
    samples = rng.integers(0, len(query), size=(2000, len(query)))
    out = {"catalog": o.dataset, "model": o.model, "queries": len(query), "documents": len(d), "relevance": relevance,
           "float32": {"recall_at_500": float(orc.mean()), "ndcg_at_10": float(ond.mean())}, "widths": {}}
    for bits in (6, 8, 10, 12):
        levels = 2**(bits - 1) - 1
        top = top500(unit(code(raw, levels).astype(np.float32)) @ unit(code(d, levels).astype(np.float32)).T)
        rc, nd = quality(top, truth)
        changers = np.array([len(set(a) - set(b)) for a, b in zip(original, top)])
        results = {"recall_at_500": float(rc.mean()), "ndcg_at_10": float(nd.mean()),
                   "recall_delta_pp_interval": (100 * np.quantile((rc - orc)[samples].mean(axis=1), [.025, .975])).tolist(),
                   "ndcg_delta_pp_interval": (100 * np.quantile((nd - ond)[samples].mean(axis=1), [.025, .975])).tolist(),
                   "queries_with_new_candidate_sets": int(np.count_nonzero(changers)),
                   "mean_number_of_candidates_replaced": float(changers.mean())}
        out["widths"][str(bits)] = results
        print(bits, json.dumps(results), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=["e5", "bge"], required=True)
    p.add_argument("--dataset", choices=["wands", "fiqa"], required=True)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
