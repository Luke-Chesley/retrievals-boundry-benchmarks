"""Read out exact candidate moves and activated embedding bins for mined repairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from run import PARAM, physical_beta, raw_vectors, stable_top, unit
from wands_transfer import data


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
    baseline = raw_vectors(str(ckpt), tk, cfg, q, o.threads)
    c0 = code(baseline, 31)
    aggregate = {"dataset": "WANDS", "model": "BGE-small-en-v1.5", "quantizer_width_bits": 6, "patches": []}
    source = json.loads(Path(__file__).with_name("guard-scaling-bge-physical.json").read_text())
    for t in source["physical"]:
        j = t["coordinate"]
        model = onnx.load(str(ckpt))
        _, actual = physical_beta(model, j, t["bias_delta"])
        updated = raw_vectors(model.SerializeToString(), tk, cfg, q, o.threads)
        c1 = code(updated, 31)
        [i] = np.flatnonzero(np.any(c0 != c1, axis=1))
        assert np.flatnonzero(c0[i] != c1[i]).tolist() == [j]
        a = stable_top(c0[i].astype(np.float32) @ index.T, len(d))
        b = stable_top(c1[i].astype(np.float32) @ index.T, len(d))
        ia, ib = np.argsort(a), np.argsort(b)
        moves = []
        words = {0: "Irrelevant", 2: "Partial", 3: "Exact"}
        for kind, change in [("admitted", set(b[:500]) - set(a[:500])), ("evicted", set(a[:500]) - set(b[:500]))]:
            for item in change:
                moves.append({"action": kind, "before": int(ia[item] + 1), "after": int(ib[item] + 1),
                              "judgment": words.get(rel[i].get(item), "Unjudged")})
        mx = np.max(abs(baseline[i]))
        stat = {"parameter": PARAM, "coordinate": j, "stored_delta": actual,
                "target_pooled_channel_before": float(baseline[i, j]), "target_pooled_channel_after": float(updated[i, j]),
                "target_channel_bin_before": int(c0[i, j]), "target_channel_bin_after": int(c1[i, j]),
                "target_row_scale": float(mx / 31.), "score_rows_equal_outside_target": len(q) - 1,
                "candidate_changes": sorted(moves, key=lambda z: (z["action"], z["before"]))}
        aggregate["patches"].append(stat)
        print(json.dumps(stat), flush=True)
    o.out.write_text(json.dumps(aggregate, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/mined-patch-detail.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
