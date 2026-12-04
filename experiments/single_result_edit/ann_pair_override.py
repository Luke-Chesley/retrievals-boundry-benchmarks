"""Compare a query-item injection to the global patch on the same IVF index."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from approximate_index_replay import query_ivf
from model_crossover import setup
from precision_sweep import code
from quantized_event_map import score_counts
from run import physical_beta, raw_vectors, stable_top, unit
from wands_transfer import data


def inject(ids, scores, order, item, item_score, margin=1e-6):
    """Add a missing target just above the cutoff, with no other score edits."""
    if not len(ids):
        return np.array([item], dtype=ids.dtype)
    if item in order:
        return order
    size = 500
    gate = float(np.min(scores)) if len(order) < size else float(scores[np.searchsorted(ids, order[-1])]) + margin
    boost = np.float32(max(gate, float(item_score)))
    pos = np.searchsorted(ids, item)
    if pos < len(ids) and ids[pos] == item:
        candidates = ids
        edited = scores.copy()
        edited[pos] = boost
    else:
        candidates = np.insert(ids, pos, item)
        edited = np.insert(scores, pos, boost)
    return candidates[stable_top(edited, min(size, len(candidates)))]


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())["bge"]
    q, d, _, tokens = setup(o, cfg)
    rel = data(o.cache)[3]
    files = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = files / "model.onnx"
    tk = Tokenizer.from_file(str(files / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def forward(path_or_bytes):
        return code(raw_vectors(path_or_bytes, tk, cfg, q, o.threads), 31)

    d = unit(code(d, 31).astype(np.float32))
    codes = forward(str(ckpt))
    q0 = unit(codes.astype(np.float32))
    rng = np.random.default_rng(2026)
    train = rng.choice(len(d), size=min(10000, len(d)), replace=False)
    center = unit(MiniBatchKMeans(n_clusters=128, batch_size=768, max_iter=15, n_init=1,
                                random_state=2026).fit(d[train]).cluster_centers_)
    assignment = np.argmax(d @ center.T, axis=1)
    written = json.loads(Path(__file__).with_name("crossover-bge-wands-6-transfer.json").read_text())
    results = []
    for t in [x for x in written["trials"] if "physical" in x]:
        v = t["physical"]
        net = onnx.load(str(ckpt))
        physical_beta(net, v["bias_coordinate"], v["delta"])
        post = forward(net.SerializeToString())
        [i] = np.flatnonzero(np.any(post != codes, axis=1))
        new_query = unit(post[i][None, :].astype(np.float32))[0]
        old_query = q0[i]
        target = int(stable_top(old_query @ d.T, 520)[t["rank_before"] - 1])
        assert rel[i].get(target) == 3
        row = {"exact_baseline_rank": t["rank_before"], "variants": {}}
        for p in (2, 4, 8, 16, 32):
            _, ids, score, old = query_ivf(old_query, d, center, assignment, p)
            _, _, _, edited = query_ivf(new_query, d, center, assignment, p)
            oracle = inject(ids, score, old, target, old_query @ d[target])
            row["variants"][str(p)] = {"baseline_target_present": bool(target in old),
                                       "global_weight_target_present": bool(target in edited),
                                       "explicit_injection_target_present": bool(target in oracle),
                                       "global_weight_candidate_changes": score_counts(old, edited, rel[i]),
                                       "injection_candidate_changes": score_counts(old, oracle, rel[i])}
        print(json.dumps(row), flush=True)
        results.append(row)
    output = {"scope": "Benchmark oracle with known WANDS query and judged Exact item; it does not infer missing relevant items.",
              "other_queries_untouched_by_injection_by_construction": len(q) - 1, "results": results}
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/ann-pair-override.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
