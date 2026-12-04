"""Check the widest-guard BGE edit under alternate ONNX runtime settings."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_crossover import setup
from plateau_runtime import encode
from precision_sweep import code
from quantized_event_map import score_counts
from run import physical_beta, stable_top, unit
from wands_transfer import data


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, tokens = setup(o, cfg)
    rel = data(o.cache)[3]
    corpus = unit(code(d, 31).astype(np.float32))
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    patch = json.loads(Path(__file__).with_name("guard-scaling-bge-physical.json").read_text())["physical"][0]
    net = onnx.load(str(ckpt))
    physical_beta(net, patch["coordinate"], patch["bias_delta"])
    proto = net.SerializeToString()

    def codes(graph, batch, threads, opt, reverse):
        items = q[::-1] if reverse else q
        z = encode(graph, tk, cfg, items, threads, batch, opt, levels=31)
        return z[::-1].copy() if reverse else z

    ref0 = codes(str(ckpt), 64, o.threads, True, False)
    ref1 = codes(proto, 64, o.threads, True, False)
    [i] = np.flatnonzero(np.any(ref0 != ref1, axis=1))
    untouched = np.arange(len(q)) != i
    result = {"WANDS_queries": len(q), "coordinate": patch["coordinate"], "variants": []}
    for batch, threads, opt, reverse in [(16, o.threads, True, False), (64, 1, True, False),
                                         (64, o.threads, True, True), (64, o.threads, False, False)]:
        a = codes(str(ckpt), batch, threads, opt, reverse)
        b = codes(proto, batch, threads, opt, reverse)
        r0 = stable_top(a[i].astype(np.float32) @ corpus.T, 500)
        r1 = stable_top(b[i].astype(np.float32) @ corpus.T, 500)
        row = {"batch": batch, "threads": threads, "onnx_optimized": opt, "reversed_input_order": reverse,
               "untouched_unrelated_codes": int(np.all(a[untouched] == b[untouched], axis=1).sum()),
               "baseline_code_rows_different_from_reference": int(np.any(a != ref0, axis=1).sum()),
               "edited_code_rows_different_from_reference": int(np.any(b != ref1, axis=1).sum()),
               "target_moves": score_counts(r0, r1, rel[i])}
        result["variants"].append(row)
        print(json.dumps(row), flush=True)
    o.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/bge-patch-runtime.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
