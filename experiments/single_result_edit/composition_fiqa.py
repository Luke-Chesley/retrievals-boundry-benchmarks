"""Replay the WANDS-selected edits on FiQA queries and the FiQA index."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import dataset, encode
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import drift, physical_beta, raw_vectors, top500, unit


def run(o):
    import onnx
    from tokenizers import Tokenizer

    folder = Path(__file__).parent
    ids, docs, queries, _, test, _ = dataset(o.cache, "fiqa")
    cfg = json.loads(Path("models.json").read_text())["e5"]
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    model = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    keys = sorted(test)
    q = [queries[k] for k in keys]
    idx = {j: i for i, j in enumerate(ids)}
    truth = [{idx[j] for j, y in test[k].items() if y > 0 and j in idx} for k in keys]
    doc = scalar_quantize(encode(o.cache, "e5", cfg, docs, False, 48, o.threads, 128, "fiqa"))

    def query(path_or_bytes):
        return codes(raw_vectors(path_or_bytes, tk, cfg, q, o.threads))

    def recall(rank):
        return np.array([len(r.intersection(t)) / len(t) if t else 0. for r, t in zip(map(set, rank), truth)])

    code = query(str(model))
    base = unit(code.astype(np.float32)) @ doc.T
    before = top500(base)
    base_recall = recall(before)
    output = {"index_documents": len(ids), "test_queries": len(q), "results": {},
              "scope": "WANDS-selected query-encoder edits; no FiQA fitting. Exhaustive cosine on the fixed int8 FiQA index."}
    for name in ("plateau-composition", "plateau-composition-20"):
        edits = json.loads((folder / (name + ".json")).read_text())["stored_edits"]
        net = onnx.load(str(model))
        for j, delta in edits:
            physical_beta(net, j, delta)
        code1 = query(net.SerializeToString())
        changed = unit(code1.astype(np.float32)) @ doc.T
        after = top500(changed)
        r = recall(after)
        result = drift(base, changed, before, after, np.arange(len(q)))
        result.update({"number_of_weights": len(edits),
                       "int8_query_codes_changed": int(np.any(code != code1, axis=1).sum()),
                       "recall_at_500_before": float(base_recall.mean()), "recall_at_500_after": float(r.mean()),
                       "judged_recall_queries_improved": int(np.sum(r > base_recall)),
                       "judged_recall_queries_worsened": int(np.sum(r < base_recall))})
        output["results"][str(len(edits))] = result
        print(json.dumps(result), flush=True)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=Path("cache"), type=Path)
    p.add_argument("--out", default=Path("experiments/single_result_edit/composition-fiqa.json"), type=Path)
    p.add_argument("--threads", default=2, type=int)
    run(p.parse_args())
