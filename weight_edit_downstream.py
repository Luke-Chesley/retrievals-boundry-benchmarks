"""Probe a fixed downstream ranker on each edited candidate set."""
import json
from pathlib import Path
import numpy as np

from benchmark import bootstrap, dataset, encode
from retriever_adapter import select_queries
from weight_edit import DATA, l2, model_info


def downstream(cache, metrics, threads):
    models = json.loads(Path("models.json").read_text())
    results = {base: {edit: {} for edit in props["outcomes"]} for base, props in metrics.items()}
    for name in DATA:
        ids, corpus, queries, train, test, _ = dataset(cache, name)
        tr, te = select_queries(queries, train, test, 1200, 1234)
        texts = [queries[k] for k in tr + te]
        mini = models["minilm"]
        minid = encode(cache, "minilm", mini, corpus, False, 40, threads, 128, name)
        miniq = encode(cache, "minilm", mini, texts, True, 40, threads, 128, name)[len(tr):]
        secondary = miniq @ minid.T
        labels = np.array([[test[q].get(d, 0) for d in ids] for q in te], dtype=np.int8)
        disc = 1 / np.log2(np.arange(2, 12))
        ideal = np.sort(labels, axis=1)[:, -10:][:, ::-1]
        norm = (np.exp2(ideal.astype(np.float64))-1) @ disc

        def ndcg(scores):
            original = np.argsort(-scores, axis=1, kind="stable")[:, :500]
            side = np.take_along_axis(secondary, original, axis=1)
            order = np.argsort(-side, axis=1, kind="stable")[:, :10]
            chosen = np.take_along_axis(original, order, axis=1)
            grades = np.take_along_axis(labels, chosen, axis=1)
            return ((np.exp2(grades.astype(np.float64))-1) @ disc) / np.maximum(norm, 1.0)

        for base, props in metrics.items():
            cfg = models[base]
            dv = encode(cache, base, cfg, corpus, False, 40, threads, 128, name)
            folder = cache / "models" / (base + "-" + cfg["revision"][:8])
            _, _, (g0,b0) = model_info(folder/"model.onnx")
            raw = np.load(cache / f"weight-edit-raw-{name}-{base}.npy", allow_pickle=False)[len(tr):]
            h = (raw-b0)/g0
            base_metrics = ndcg(l2(raw) @ dv.T)
            for edit, row in props["outcomes"].items():
                g, b = (np.asarray(row[k], dtype=np.float32) for k in ("gamma", "beta"))
                y = ndcg(l2(h*g+b) @ dv.T)
                diff = y-base_metrics
                lo, hi = bootstrap(diff,1234)
                results[base][edit][name] = {
                    "delta":float(diff.mean()), "ci":[float(lo),float(hi)],
                    "frozen":float(base_metrics.mean()), "value":float(y.mean())}
    return results


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/weight_edit"))
    p.add_argument("--threads",type=int,default=6)
    a=p.parse_args()
    m=json.loads((a.out/"metrics.json").read_text())
    (a.out/"downstream.json").write_text(json.dumps(downstream(a.cache,m,a.threads),indent=2)+"\n")
