"""Replay frozen single-weight patches through a deterministic IVF simulation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from model_crossover import setup
from precision_sweep import code
from run import physical_beta, rank, raw_vectors, stable_top, top500, unit


def query_ivf(q, docs, centroids, assignments, probes):
    cells = stable_top(centroids @ q, probes)
    ids = np.flatnonzero(np.isin(assignments, cells))
    score = docs[ids] @ q
    order = ids[stable_top(score, min(500, len(ids)))]
    return cells, ids, score, order


def run(o):
    import onnx
    from tokenizers import Tokenizer

    o.model, o.dataset = "bge", "wands"
    cfg = json.loads(Path("models.json").read_text())[o.model]
    q, d, label, tokens = setup(o, cfg)
    source = json.loads(Path(__file__).with_name("crossover-bge-wands-6-transfer.json").read_text())
    patches = [x for x in source["trials"] if "physical" in x]
    f = o.cache / "models" / ("bge-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=tokens)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")

    def after(net):
        return code(raw_vectors(net, tk, cfg, q, o.threads), 31)

    d = unit(code(d, 31).astype(np.float32))
    original = after(str(ckpt))
    q0 = unit(original.astype(np.float32))
    refs = top500(q0 @ d.T)
    rng = np.random.default_rng(2026)
    train = rng.choice(len(d), size=min(10000, len(d)), replace=False)
    centers = MiniBatchKMeans(n_clusters=o.cells, batch_size=768, max_iter=15, n_init=1,
                             random_state=2026).fit(d[train]).cluster_centers_
    centers = unit(centers)
    assignments = np.argmax(d @ centers.T, axis=1)
    output = {"method": "Frozen IVF with k-means centroids; no vector quantization beyond the 6-bit query/item codes.",
              "clustering_digest": hashlib.sha256(centers.tobytes()).hexdigest(), "cells": len(centers),
              "catalog_size": len(d), "queries": len(q), "operating_points": {}, "edits": []}
    for p in o.probes:
        recalls, sizes = [], []
        for x, reference in zip(q0, refs):
            _, ids, _, approximate = query_ivf(x, d, centers, assignments, p)
            sizes.append(len(ids))
            recalls.append(len(set(approximate) & set(reference)) / 500.)
        output["operating_points"][str(p)] = {"mean_candidates_scored": float(np.mean(sizes)),
                                               "mean_overlap_with_exact_top500": float(np.mean(recalls))}

    for t in patches:
        v = t["physical"]
        net = onnx.load(str(ckpt))
        physical_beta(net, v["bias_coordinate"], v["delta"])
        modified = after(net.SerializeToString())
        [i] = np.flatnonzero(np.any(modified != original, axis=1))
        x, y = q0[i], unit(modified[i][None, :].astype(np.float32))[0]
        before = stable_top(x @ d.T, 520)
        j = int(before[t["rank_before"] - 1])
        if j not in label[i]:
            raise ValueError("Target not reconstructed")
        report = {"exact_rank_before": t["rank_before"], "exact_rank_after": v["rank_after"],
                  "unchanged_other_query_codes": len(q) - 1, "variants": {}}
        for p in o.probes:
            c0, d0, z0, r0 = query_ivf(x, d, centers, assignments, p)
            c1, d1, z1, r1 = query_ivf(y, d, centers, assignments, p)

            def target_rank(ids, values):
                ix = np.flatnonzero(ids == j)
                return rank(values, ix[0]) if ix.size else None

            report["variants"][str(p)] = {"rank_before": target_rank(d0, z0), "rank_after": target_rank(d1, z1),
                                          "admitted_before": bool(j in r0), "admitted_after": bool(j in r1),
                                          "target_probe_cells_changed": set(c0) != set(c1),
                                          "target_candidate_replacements": len(set(r1) - set(r0))}
        output["edits"].append(report)
        print(json.dumps(report), flush=True)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/approximate-index-replay.json"))
    p.add_argument("--cells", type=int, default=128)
    p.add_argument("--probes", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
