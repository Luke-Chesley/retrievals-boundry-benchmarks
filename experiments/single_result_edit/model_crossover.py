"""Cross model and dataset to separate quantized one-bias locality from domain."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import dataset, encode
from precision_sweep import code as quantize_codes, find as find_at_width
from quantized_event_map import events, score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes, propose
from run import drift, physical_beta, rank, raw_vectors, stable_top, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def setup(o, cfg):
    if o.dataset == "wands":
        q, d, _, rel, _, _ = data(o.cache)
        fit = sorted((i for i, s in enumerate(q) if not held_out(s)),
                     key=lambda i: hashlib.sha256(("quant-plateau:" + normalized_query(q[i])).encode()).digest())[32:]
        positives = {i: {j for j, y in rel[i].items() if y == 3} for i in fit}
        if o.model == "e5":
            docs = wands_embeddings(o.cache, q, d, o.threads)[1]
        else:
            order = sorted(range(len(d)), key=lambda i: (len(d[i]), i))
            chunks = [encode(o.cache, o.model, cfg, [d[i] for i in order[k:k + 2048]], False, 64, o.threads, 64,
                             "wands-locality-crossover") for k in range(0, len(d), 2048)]
            z = np.concatenate(chunks)
            docs = np.empty_like(z)
            docs[order] = z
        return q, docs, positives, 64

    ids, d, q, train, test, _ = dataset(o.cache, "fiqa")
    fit_keys = sorted(train, key=lambda k: hashlib.sha256(("bge-single-edit:" + k).encode()).digest())[:128]
    keys = fit_keys + sorted(test)
    pos_idx = {k: i for i, k in enumerate(ids)}
    positives = {i: {pos_idx[j] for j, y in train[k].items() if y > 0 and j in pos_idx}
                 for i, k in enumerate(fit_keys) if i >= 32}
    docs = encode(o.cache, o.model, cfg, d, False, 48, o.threads, 128, "fiqa")
    return [q[k] for k in keys], docs, positives, 128


def run(o):
    import onnx
    from tokenizers import Tokenizer

    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, docs, positives, max_tokens = setup(o, cfg)
    levels = 2**(o.bits - 1) - 1
    d = scalar_quantize(docs) if o.bits == 8 else unit(quantize_codes(docs, levels).astype(np.float32))
    f = o.cache / "models" / (o.model + "-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=max_tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    raw = raw_vectors(str(ckpt), tk, cfg, q, o.threads)
    quantize = codes if o.bits == 8 else lambda x: quantize_codes(x, levels)
    initial = quantize(raw)
    external_q, external_base, external_key = [], None, None
    if o.external_wands or o.external_fiqa:
        if o.external_wands and o.dataset == "fiqa":
            source = data(o.cache)[0]
            external_key = "external_wands_query_strings"
        elif o.external_fiqa and o.dataset == "wands":
            _, _, all_fiqa, _, test_fiqa, _ = dataset(o.cache, "fiqa")
            source = [all_fiqa[k] for k in sorted(test_fiqa)]
            external_key = "external_fiqa_query_strings"
        else:
            raise ValueError("The external strings must come from the other catalog")
        used = {normalized_query(s) for s in q}
        for s in source:
            k = normalized_query(s)
            if k not in used:
                used.add(k)
                external_q.append(s)
        cext = quantize(raw_vectors(str(ckpt), tk, cfg, external_q, o.threads))
        external_base = unit(cext.astype(np.float32)) @ d.T
    score = unit(initial.astype(np.float32)) @ d.T
    targets = []
    for i, truth in positives.items():
        r = stable_top(score[i], 520)
        for n in range(500, 520):
            if int(r[n]) in truth:
                targets.append((n + 1, i, int(r[n])))
                break
    wands_rel = data(o.cache)[3] if o.dataset == "wands" and o.external_fiqa else None
    isolated = list(events(raw)) if o.bits == 8 else []
    output = {"model": o.model, "dataset": o.dataset, "queries_with_guard": len(q), "documents": len(d),
              "target_search_queries": len(positives), "near_miss_targets": len(targets), "isolated_first_events": len(isolated),
              "queries_with_isolated_first_events": len({i for i, j, s, x in isolated}), "trials": []}
    if o.bits != 8:
        output["bits"] = o.bits
        output.pop("isolated_first_events")
        output.pop("queries_with_isolated_first_events")
    for before, i, item in sorted(targets):
        protected = np.flatnonzero(np.arange(len(q)) != i)
        options = (propose(raw, d, i, item, protected, .8) if o.bits == 8
                   else find_at_width(raw, d, i, item, levels, protected))
        result = {"rank_before": before, "conservative_one_bias_proposals": len(options)}
        for _, j, v in sorted(options)[:5]:
            net = onnx.load(str(ckpt))
            _, delta = physical_beta(net, j, v)
            edited = quantize(raw_vectors(net.SerializeToString(), tk, cfg, q, o.threads))
            if not np.array_equal(edited[protected], initial[protected]):
                continue
            s = unit(edited[i][None, :].astype(np.float32))[0] @ d.T
            if rank(s, item) <= 500:
                result["physical"] = {"rank_after": rank(s, item), "delta": delta, "bias_coordinate": j,
                                      "unchanged_other_code_rows": len(protected),
                                      "same_query_other_scores_changed": int(np.count_nonzero(np.delete(s != (unit(initial[i][None, :].astype(np.float32))[0] @ d.T), item)))}
                if wands_rel is not None:
                    result["physical"]["target_judgment_moves"] = score_counts(stable_top(score[i], 500), stable_top(s, 500), wands_rel[i])
                if external_base is not None:
                    after = quantize(raw_vectors(net.SerializeToString(), tk, cfg, external_q, o.threads))
                    scores = unit(after.astype(np.float32)) @ d.T
                    result[external_key] = drift(external_base, scores, top500(external_base),
                                                                  top500(scores), np.arange(len(external_q)))
                break
        print(json.dumps(result), flush=True)
        output["trials"].append(result)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", choices=["e5", "bge"], required=True)
    p.add_argument("--dataset", choices=["wands", "fiqa"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bits", type=int, choices=[6, 8, 10], default=8)
    audit = p.add_mutually_exclusive_group()
    audit.add_argument("--external-wands", action="store_true")
    audit.add_argument("--external-fiqa", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
