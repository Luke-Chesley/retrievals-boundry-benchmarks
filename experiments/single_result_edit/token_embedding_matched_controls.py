"""Compare the selected word-embedding coordinate with equal-size row controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import make_target, rank, raw_vectors, unit
from token_embedding_edit import WORD, instrument
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def run(o):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer

    q, products, _, rel, _, _ = data(o.cache)
    _, d = wands_embeddings(o.cache, q, products, o.threads)
    cfg = json.loads(Path("models.json").read_text())["e5"]
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    src = onnx.load(str(ckpt))
    width = next(a.dims[1] for a in src.graph.initializer if a.name == WORD)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = o.threads
    opt.inter_op_num_threads = 1
    proxy = ort.InferenceSession(instrument(src, width).SerializeToString(), sess_options=opt, providers=["CPUExecutionProvider"])
    needed = {x.name for x in proxy.get_inputs()}
    baseline = unit(raw_vectors(str(ckpt), tk, cfg, q, o.threads))
    design = sorted((i for i, s in enumerate(q) if not held_out(s)),
                    key=lambda i: hashlib.sha256(("single-beta-guard:" + normalized_query(q[i])).encode()).digest())
    aimed, seen = [], set()
    for lo, hi in ((501, 520), (555, 590)):
        t = make_target(baseline, d, design[32:], rel, lo, hi, seen)
        if t:
            aimed.append(t)
            seen.add(t[1])
    src_edits = json.loads(Path(__file__).with_name("token-embedding-edit.json").read_text())
    out = {"controls_per_target": o.controls, "scope": "Same token row, same absolute weight perturbation; full-catalog scoring of the instrumented query encoder.",
           "targets": []}
    for t, (_, qi, item) in zip(src_edits["targets"], aimed):
        if not t["physical"]:
            continue
        p = t["physical"][0]
        row, col = p["token_row_and_coordinate"]
        delta = p["stored_delta"]
        e = tk.encode(cfg["query_prefix"] + q[qi])
        ids0, mask0 = np.asarray(e.ids), np.asarray(e.attention_mask)
        row_positions = np.flatnonzero(ids0 == row)
        rng = np.random.default_rng(1882)
        alternative = rng.choice([k for k in range(width) if k != col], size=o.controls, replace=False)
        trials = [(col, 0.), (col, delta), (col, -delta)] + [(k, s * abs(delta)) for k in alternative for s in (-1., 1.)]
        ranks = []
        for start in range(0, len(trials), 32):
            specs = trials[start:start + 32]
            ids = np.repeat(ids0[None, :], len(specs), axis=0)
            mask = np.repeat(mask0[None, :], len(specs), axis=0)
            extra = np.zeros((*ids.shape, width), np.float32)
            for i, (k, dx) in enumerate(specs):
                extra[i, row_positions, k] = dx
            inp = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids), "edit_word_delta": extra}
            y = proxy.run(None, {k: v for k, v in inp.items() if k in needed})[0]
            pooled = (y * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
            for s in unit(pooled.astype(np.float32)) @ d.T:
                ranks.append(rank(s, item))
        other = np.asarray(ranks[3:]).reshape(-1, 2)
        result = {"fit_rank_before": t["rank_before"], "physical_edit_rank_after_in_original_replay": p["rank_after"],
                  "instrumented_reference_rank": ranks[0], "selected_direction_rank": ranks[1], "reverse_sign_rank": ranks[2],
                  "other_coordinates_admitting_target_with_either_sign": int(np.count_nonzero(np.min(other, axis=1) <= 500)),
                  "best_other_rank": int(other.min()), "alternative_rank_pairs_by_coordinate": [[int(k), int(a), int(b)] for k, (a, b) in zip(alternative, other)]}
        print(json.dumps(result), flush=True)
        out["targets"].append(result)
    o.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/token-embedding-matched-controls.json"))
    p.add_argument("--controls", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
