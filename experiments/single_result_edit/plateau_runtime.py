"""Test whether WANDS int8 composition survives E5 batching and ONNX settings."""
import argparse
import json
from pathlib import Path

import numpy as np

from precision_sweep import code
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import physical_beta, top500, unit
from wands_transfer import data, wands_embeddings


def encode(graph, tokenizer, config, queries, threads, batch, optimize, levels=127):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                                    if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    sess = ort.InferenceSession(graph, sess_options=opt, providers=["CPUExecutionProvider"])
    out, names = [], {p.name for p in sess.get_inputs()}
    for i in range(0, len(queries), batch):
        tok = tokenizer.encode_batch([config["query_prefix"] + s for s in queries[i:i + batch]])
        ids = np.asarray([t.ids for t in tok], dtype=np.int64)
        attn = np.asarray([t.attention_mask for t in tok], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": attn, "token_type_ids": np.zeros_like(ids)}
        x = sess.run(None, {k: v for k, v in inputs.items() if k in names})[0]
        v = x[:, 0] if config["pooling"] == "cls" else (x * attn[:, :, None]).sum(1) / attn.sum(1, keepdims=True)
        out.append(v.astype(np.float32))
    pooled = np.concatenate(out)
    return codes(pooled) if levels == 127 else code(pooled, levels)


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, d, _, _, _, _ = data(o.cache)
    _, dense = wands_embeddings(o.cache, q, d, o.threads)
    doc = scalar_quantize(dense)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    models = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = models / "model.onnx"
    tokenizer = Tokenizer.from_file(str(models / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    edits = json.loads(Path(__file__).with_name("plateau-composition-20.json").read_text())["stored_edits"]
    weights = onnx.load(str(ckpt))
    for j, delta in edits:
        physical_beta(weights, j, delta)
    patched = weights.SerializeToString()

    def run_variant(threads, batch, optimize, reverse):
        order = np.arange(len(q))
        if reverse:
            order = order[::-1].copy()
        qt = [q[i] for i in order]
        inverse = np.argsort(order)
        return (encode(str(ckpt), tokenizer, cfg, qt, threads, batch, optimize)[inverse],
                encode(patched, tokenizer, cfg, qt, threads, batch, optimize)[inverse])

    def candidates(c):
        return top500(unit(c.astype(np.float32)) @ doc.T)

    base0, patch0 = run_variant(o.threads, 64, True, False)
    affected0 = np.any(base0 != patch0, axis=1)
    ref_rank = candidates(patch0)
    result = {"queries": len(q), "available_docs": len(d), "number_of_weights": len(edits),
              "reference_queries_with_changed_codes": int(affected0.sum()), "variants": []}
    for threads, batch, optimize, reverse in [(o.threads, 16, True, False), (1, 64, True, False),
                                               (o.threads, 64, True, True), (o.threads, 64, False, False)]:
        base, patch = run_variant(threads, batch, optimize, reverse)
        baseline_drift = np.any(base0 != base, axis=1)
        affected = np.any(base != patch, axis=1)
        r = candidates(patch)
        stats = {"threads": threads, "batch": batch, "optimized": optimize, "reversed_queries": reverse,
                 "baseline_code_rows_different_from_reference": int(baseline_drift.sum()),
                 "edited_code_rows_different_from_reference": int(np.any(patch0 != patch, axis=1).sum()),
                 "newly_affected_queries": int(np.sum(affected & ~affected0)),
                 "reference_affected_queries_no_longer_affected": int(np.sum(affected0 & ~affected)),
                 "edited_top500_sets_different_from_reference": sum(set(a) != set(b) for a, b in zip(r, ref_rank))}
        result["variants"].append(stats)
        print(json.dumps(stats), flush=True)
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/plateau-runtime.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
