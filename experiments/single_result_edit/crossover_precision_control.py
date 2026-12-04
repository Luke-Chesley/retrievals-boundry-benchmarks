"""Apply the exact BGE FiQA patch under several score precisions without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from precision_sweep import code
from run import physical_beta, rank, raw_vectors, stable_top, top500, unit


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "fiqa"
    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, d, positive, max_tokens = setup(o, cfg)
    patch_evidence = json.loads(Path(__file__).with_name("crossover-bge-fiqa-10.json").read_text())
    t = next(t for t in patch_evidence["trials"] if "physical" in t)
    patch = t["physical"]
    model = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    tk = Tokenizer.from_file(str(model / "tokenizer.json"))
    tk.enable_truncation(max_length=max_tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    ckpt = model / "model.onnx"
    raw = raw_vectors(str(ckpt), tk, cfg, q, o.threads)
    net = onnx.load(str(ckpt))
    physical_beta(net, patch["bias_coordinate"], patch["delta"])
    raw2 = raw_vectors(net.SerializeToString(), tk, cfg, q, o.threads)
    ten0, ten1 = code(raw, 511), code(raw2, 511)
    [i] = np.flatnonzero(np.any(ten1 != ten0, axis=1))
    d10 = unit(code(d, 511).astype(np.float32))
    item = int(stable_top(unit(ten0[i][None, :].astype(np.float32))[0] @ d10.T, 520)[t["rank_before"] - 1])
    if item not in positive[i]:
        raise ValueError("Recorded target not reconstructed")
    keep = np.arange(len(q)) != i
    audit = {}
    for width in ("float32", 6, 8, 10, 12):
        if width == "float32":
            orig, edit, doc = unit(raw), unit(raw2), d
        else:
            k = 2**(width - 1) - 1
            orig, edit, doc = [unit(code(a, k).astype(np.float32)) for a in (raw, raw2, d)]
        a, b = orig @ doc.T, edit @ doc.T
        before, after = rank(a[i], item), rank(b[i], item)
        r0, r1 = top500(a), top500(b)
        audit[str(width)] = {"target_rank_before": before, "target_rank_after": after,
                             "other_score_rows_bitwise_unchanged": int(np.all(a[keep] == b[keep], axis=1).sum()),
                             "other_top500_sets_changed": sum(set(x) != set(y) for x, y in zip(r0[keep], r1[keep]))}
        print(width, audit[str(width)], flush=True)
    output = {"unchanged_checkpoint_edit": patch["delta"], "other_queries": len(q) - 1, "precision": audit}
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/crossover-precision-control.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
