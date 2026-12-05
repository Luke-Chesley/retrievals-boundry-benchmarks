"""Report target-query candidate moves for the verified rare-word BGE case."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from quantized_event_map import score_counts
from run import rank, raw_vectors, stable_top, unit
from token_embedding_edit import WORD
from wands_transfer import data


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, width = setup(o, cfg)
    rel = data(o.cache)[3]
    src = json.loads(Path(__file__).with_name(o.source).read_text())["targets"][0]
    p = src["physical"][0]
    token, col = p["token_row_and_coordinate"]
    folder = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = folder / "model.onnx"
    tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tk.enable_truncation(max_length=width)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    [i] = np.flatnonzero([token in tk.encode(cfg["query_prefix"] + x).ids for x in q])
    net = onnx.load(str(ckpt))
    w = next(t for t in net.graph.initializer if t.name == WORD)
    t = onnx.numpy_helper.to_array(w).copy()
    t[token, col] += np.float32(p["stored_delta"])
    w.CopyFrom(onnx.numpy_helper.from_array(t, WORD))
    old = unit(raw_vectors(str(ckpt), tk, cfg, [q[i]], o.threads))[0] @ d.T
    new = unit(raw_vectors(net.SerializeToString(), tk, cfg, [q[i]], o.threads))[0] @ d.T
    target = int(stable_top(old, max(520, src["rank_before"]))[src["rank_before"] - 1])
    if rel[i].get(target) != 3:
        raise ValueError("Target Exact judgment did not reconstruct")
    r0, r1 = stable_top(old, 500), stable_top(new, 500)
    out = {"source": o.source, "parameter": [token, col], "rank_before": rank(old, target),
           "rank_after": rank(new, target), "target_candidate_moves": score_counts(r0, r1, rel[i]),
           "other_document_scores_changed_within_target_query": int(np.count_nonzero(np.delete(old != new, target))),
           "scope": "One saved float; standalone target query batch with frozen WANDS item index."}
    print(json.dumps(out), flush=True)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-bge-detail.json"))
    p.add_argument("--source", default="token-embedding-bge-rare.json")
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
