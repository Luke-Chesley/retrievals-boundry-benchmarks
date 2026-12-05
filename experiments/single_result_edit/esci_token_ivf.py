"""Does a two-sided rare-token repair still add a candidate in approximate retrieval?"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ann_pair_override import inject
from approximate_index_replay import query_ivf
from quantized_event_map import score_counts
from run import rank, raw_vectors, stable_top, top500, unit
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, _, d, grades, groups = esci_inputs(o, cfg)
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    train = np.random.default_rng(971).choice(len(d), min(8000, len(d)), replace=False)
    centers = unit(MiniBatchKMeans(n_clusters=64, batch_size=768, max_iter=15, n_init=1, random_state=971)
                   .fit(d[train]).cluster_centers_)
    assignment = np.argmax(d @ centers.T, axis=1)
    test = unit(raw_vectors(str(ckpt), tk, cfg, [q[i] for i in groups["test"]], o.threads))
    best = top500(test @ d.T)
    points = (2, 4, 8, 16, 32, 48, 64)
    measurements = {}
    for p in points:
        overlaps = []
        for i, x in enumerate(test):
            approx = query_ivf(x, d, centers, assignment, p)[-1]
            overlaps.append(len(set(approx) & set(best[i])) / 500.)
        measurements[str(p)] = float(np.mean(overlaps))
    output = {"catalog_size": len(d), "ivf_cells": 64, "test_query_count": len(test), "ivf_overlap_at500": measurements, "targets": []}
    for name, idx in [("token-embedding-esci-both-sides-buffered.json", 0), ("token-embedding-esci-deep-both-sides.json", 1)]:
        item_case = json.loads(Path(__file__).with_name(name).read_text())["targets"][idx]
        edit = item_case["physical"][0]
        token, col = edit["token_row_and_coordinate"]
        [i] = np.flatnonzero([token in tk.encode(cfg["query_prefix"] + x).ids for x in q])
        x = unit(raw_vectors(str(ckpt), tk, cfg, [q[i]], o.threads))[0]
        t = int(stable_top(x @ d.T, item_case["rank_before"])[-1])
        if grades[i].get(t) != 3:
            raise ValueError("Did not recover the saved Exact target")
        m = onnx.load(str(ckpt))
        w = next(a for a in m.graph.initializer if a.name == WORD)
        sw = onnx.numpy_helper.to_array(w).copy()
        sw[token, col] += np.float32(edit["stored_delta"])
        w.CopyFrom(onnx.numpy_helper.from_array(sw, WORD))
        y = unit(raw_vectors(m.SerializeToString(), tk, cfg, [q[i]], o.threads))[0]
        entry = {"exact_original_rank": item_case["rank_before"], "exact_edited_rank": rank(y @ d.T, t), "variants": {}}
        for p in points:
            c0, d0, s0, actual = query_ivf(x, d, centers, assignment, p)
            c1, d1, s1, edited = query_ivf(y, d, centers, assignment, p)
            injected = inject(d0, s0, actual, t, x @ d[t])
            entry["variants"][str(p)] = {"original_candidate_present": bool(t in actual), "edited_candidate_present": bool(t in edited),
                                          "explicit_injection_present": bool(t in injected), "searched_cells_changed": set(c0) != set(c1),
                                          "edited_judgment_moves": score_counts(actual, edited, grades[i]),
                                          "injected_judgment_moves": score_counts(actual, injected, grades[i])}
        output["targets"].append(entry)
        print(json.dumps(entry), flush=True)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-token-ivf.json"))
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
