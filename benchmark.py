"""Public-relevance benchmark for fixed-budget retrieval swaps."""
import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer

K, DEPTH, HEAD, TAIL_START = 500, 2000, 10, 250
BUDGETS = (10, 25, 50)
BASES = ("bm25", "bge")
DATASETS = {
    "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d",
    "scifact": "5f7d1de60b170fc8027bb7898e2efca1",
    "fiqa": "17918ed23cd04fb15047f73e6c3bd9d9",
}
SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"


def download(url, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "25",
                    url, "-o", str(tmp)], check=True)
    tmp.replace(destination)


def dataset(cache, name):
    archive = cache / f"{name}.zip"
    download(SOURCE + name + ".zip", archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != DATASETS[name]:
        raise ValueError(f"Unexpected archive digest for {name}: {digest}")
    with zipfile.ZipFile(archive) as z:
        def jsonl(key):
            return [json.loads(line) for line in io.TextIOWrapper(z.open(f"{name}/{key}.jsonl"))]
        corpus = sorted(jsonl("corpus"), key=lambda x: x["_id"])
        ids = [d["_id"] for d in corpus]
        if len(ids) <= DEPTH or len(set(ids)) != len(ids):
            raise ValueError("Corpus must contain more than 2,000 unique documents")
        docs = [(d.get("title", "") + " " + d["text"]).strip() for d in corpus]
        queries = {q["_id"]: q["text"] for q in jsonl("queries")}
        qrels = {}
        splits = ("train", "dev", "test") if name == "nfcorpus" else ("train", "test")
        for split in splits:
            rows = csv.reader(io.TextIOWrapper(z.open(f"{name}/qrels/{split}.tsv")), delimiter="\t")
            next(rows)
            entries = {}
            for q, d, value in rows:
                entries.setdefault(q, {})[d] = int(value)
            qrels[split] = entries
    # NFCorpus can expose the same query text under distinct split IDs. Purge both.
    normal = lambda s: " ".join(s.casefold().split())
    held_text = {normal(queries[q]) for q in qrels["test"]}
    dev = qrels.get("dev", {})
    dev_text = {normal(queries[q]) for q in dev}
    pool = {q: v for q, v in qrels["train"].items() if normal(queries[q]) not in dev_text}
    pool.update(dev)
    train = {q: v for q, v in pool.items()
             if q not in qrels["test"] and normal(queries[q]) not in held_text}
    return ids, docs, queries, train, qrels["test"], len(pool) - len(train)


class BM25:
    """Okapi BM25, k1=1.2, b=.75, positive Robertson IDF."""
    def __init__(self, docs):
        self.vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        counts = self.vec.fit_transform(docs).tocsr()
        lens = np.asarray(counts.sum(axis=1)).ravel()
        norm = 1.2 * (.25 + .75 * lens / np.maximum(1, lens.mean()))
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log1p((len(docs) - df + .5) / (df + .5))
        denom = counts.data + np.repeat(norm, np.diff(counts.indptr))
        counts.data *= (2.2 * idf[counts.indices] / denom).astype(np.float32)
        self.mat = counts.T.tocsr()

    def __call__(self, queries):
        q = self.vec.transform(queries)
        q.data.fill(1)
        return (q @ self.mat).toarray()


def encode(cache, key, model_cfg, texts, is_query, batch_size, threads, max_tokens, run_tag):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    fingerprint = hashlib.sha256()
    for t in texts:
        fingerprint.update(t.encode() + b"\0")
    folder = cache / "embeddings" / run_tag
    out = folder / f"{key}-{model_cfg['revision'][:8]}-{'q' if is_query else 'd'}-{max_tokens}-{fingerprint.hexdigest()[:16]}.npy"
    if out.exists():
        return np.load(out, allow_pickle=False)
    folder.mkdir(parents=True, exist_ok=True)
    model_dir = cache / "models" / (key + "-" + model_cfg["revision"][:8])
    url = f"https://huggingface.co/{model_cfg['id']}/resolve/{model_cfg['revision']}/"
    model = model_dir / "model.onnx"
    tok = model_dir / "tokenizer.json"
    download(url + model_cfg["onnx"], model)
    download(url + "tokenizer.json", tok)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(tok))
    tokenizer.enable_truncation(max_length=max_tokens)
    pad_token = model_cfg.get("pad_token", "[PAD]")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad_token), pad_token=pad_token)
    prefix = model_cfg["query_prefix"] if is_query else model_cfg["doc_prefix"]
    batches = []
    for i in range(0, len(texts), batch_size):
        packets = tokenizer.encode_batch([prefix + t for t in texts[i:i + batch_size]])
        ids = np.asarray([x.ids for x in packets], dtype=np.int64)
        mask = np.asarray([x.attention_mask for x in packets], dtype=np.int64)
        available = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        h = sess.run(None, {x.name: available[x.name] for x in sess.get_inputs()})[0]
        if h.ndim != 3:
            raise ValueError(f"Expected token embeddings for {key}, got {h.shape}")
        x = h[:, 0] if model_cfg["pooling"] == "cls" else (
            (h * mask[:, :, None]).sum(axis=1) / np.maximum(1, mask.sum(axis=1))[:, None])
        x = x.astype(np.float32)
        batches.append(x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True)))
        if not is_query and i % (batch_size * 40) == 0:
            print(f"{run_tag}: {key} documents {i}/{len(texts)}", flush=True)
    embeddings = np.concatenate(batches)
    np.save(out, embeddings, allow_pickle=False)
    return embeddings


def stable_top(scores, n):
    return np.argsort(-scores, kind="stable")[:n]


def alignment_features(documents, all_scores, base_key):
    """All features depend on public models and raw ranks, never on qrels."""
    cols = []
    for key, scores in all_scores.items():
        x = scores[documents]
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(scores) + 1)
        cols.extend([np.clip((x - x.mean()) / max(float(x.std()), 1e-6), -12, 12),
                     -np.log(ranks[documents] / DEPTH)])
    assert base_key in all_scores
    return np.asarray(cols, dtype=np.float32).T


def normalized_gain(grades):
    return np.exp2(grades.astype(np.float64)) - 1


def grade_for(ids, judgments):
    return np.asarray([judgments.get(d, 0) for d in ids], dtype=np.int16)


def pair_data(x, labels, scheme, rng, max_per_positive=12):
    """Positive is always the higher grade; unjudged is a training proxy for 0."""
    gains = normalized_gain(labels)
    ps = np.flatnonzero(labels > 0)
    diffs, weights = [], []
    for p in ps:
        lower = np.flatnonzero(labels < labels[p])
        if scheme.startswith("boundary"):
            if p < K:
                continue
            lower = lower[(lower >= HEAD) & (lower < K)]
        if not len(lower):
            continue
        # Same number per positive across objectives where eligible, matched seed.
        ns = rng.choice(lower, min(max_per_positive, len(lower)), replace=False)
        diffs.extend(x[p] - x[ns])
        if scheme == "boundary_gain":
            weights.extend(gains[p] - gains[ns])
        else:
            weights.extend(np.ones(len(ns)))
    if not diffs:
        return np.empty((0, x.shape[1])), np.empty(0)
    return np.asarray(diffs), np.asarray(weights)


def fit(xs, ys, scheme, seed):
    pieces = [pair_data(x, y, scheme, np.random.default_rng(seed + i))
              for i, (x, y) in enumerate(zip(xs, ys))]
    x = np.concatenate([z[0] for z in pieces], axis=0).astype(np.float64)
    if not len(x):
        raise ValueError(f"No training pairs for {scheme}")
    sample_weights = np.concatenate([z[1] for z in pieces])
    nonunit_weights = int(np.count_nonzero(sample_weights != 1))
    sample_weights /= sample_weights.sum()

    def objective(w):
        margin = x @ w
        loss = np.dot(sample_weights, np.logaddexp(0, -margin)) + .005 * (w @ w)
        grad = -x.T @ (sample_weights * expit(-margin)) + .01 * w
        return loss, grad

    sol = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                   options={"maxiter": 150})
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x, len(x), sum(bool(len(z[1])) for z in pieces), nonunit_weights


def swap(scored, budget, k=K, head=HEAD):
    """Replace incumbent slots only when a challenger strictly wins; protect the head."""
    order = np.arange(len(scored))
    if not 0 <= head <= k <= len(order) or budget < 0:
        raise ValueError("Invalid cutoff, protected head or budget")
    worst = sorted(range(head, k), key=lambda j: (scored[j], -j))
    best = sorted(range(k, len(scored)), key=lambda j: (-scored[j], j))
    pairs = []
    for i, j in list(zip(worst, best))[:budget]:
        if scored[j] <= scored[i]:
            break
        order[i], order[j] = j, i
        pairs.append((i, j))
    return order, pairs


def metrics(docs, judgments, downstream=None):
    g = normalized_gain(grade_for(docs, judgments))
    ideal = normalized_gain(np.asarray(sorted(judgments.values(), reverse=True), dtype=np.int16))
    def ndcg(n):
        def dcg(v):
            v = v[:n]
            return np.sum(v / np.log2(np.arange(2, len(v) + 2)))
        denom = dcg(ideal)
        return dcg(g) / denom if denom else 0.0
    positives = sum(x > 0 for x in judgments.values())
    result = {
        "ndcg10": ndcg(10),
        "ndcg500": ndcg(K),
        "recall500": np.count_nonzero(g[:K]) / max(1, positives),
        "set_gain500": float(g[:K].sum()) / max(1, float(ideal[:K].sum())),
        "pool_recall2000": np.count_nonzero(g[:DEPTH]) / max(1, positives),
        "judged2000": sum(d in judgments for d in docs[:DEPTH]) / DEPTH,
    }
    if downstream is not None:
        ii = stable_top(np.asarray(downstream)[:K], 10)
        ideal_top = ideal[:10]
        discounts = np.log2(np.arange(2, len(ii) + 2))
        denom = np.sum(ideal_top / discounts[:len(ideal_top)])
        result["downstream_ndcg10"] = float(np.sum(g[ii] / discounts) / denom) if denom else 0.0
    return result


def bootstrap(delta, seed, resamples=2000):
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, len(delta), size=(resamples, len(delta)))
    return np.quantile(delta[ii].mean(axis=1), [.025, .975])


def run_one(cache, name, args, model_cfg):
    started = time.monotonic()
    ids, docs, queries, train, test, overlap = dataset(cache, name)
    train_ids = sorted(q for q, js in train.items() if any(v > 0 for v in js.values()))
    rng = np.random.default_rng(args.seed)
    graded = [q for q in train_ids if max(train[q].values()) > 1]
    if len(train_ids) > args.train_cap:
        # Retain public development queries with graded supervision before sampling the rest.
        keep = sorted(rng.choice(graded, args.train_cap, replace=False)) if len(graded) > args.train_cap else graded
        remaining = sorted(set(train_ids) - set(keep))
        train_ids = sorted(keep + rng.choice(remaining, args.train_cap - len(keep), replace=False).tolist())
    test_ids = sorted(q for q, js in test.items() if any(v > 0 for v in js.values()))
    if args.test_limit:
        test_ids = test_ids[:args.test_limit]
    qids = train_ids + test_ids
    qtexts = [queries[q] for q in qids]
    lexical = BM25(docs)
    embeddings = {key: (
        encode(cache, key, cfg, qtexts, True, args.batch_size, args.threads, args.max_tokens, name),
        encode(cache, key, cfg, docs, False, args.batch_size, args.threads, args.max_tokens, name),
    ) for key, cfg in model_cfg.items()}
    views = {base: [] for base in BASES}
    baseline_records = []
    for i in range(0, len(qids), args.retrieval_batch_size):
        end = i + args.retrieval_batch_size
        scores = {"bm25": lexical(qtexts[i:end])}
        scores.update({key: q[i:end] @ d.T for key, (q, d) in embeddings.items()})
        for local, qid in enumerate(qids[i:end]):
            per_key = {key: val[local] for key, val in scores.items()}
            training = i + local < len(train_ids)
            js = (train if training else test)[qid]
            for key, vals in per_key.items():
                if training and key not in BASES:
                    continue
                top = stable_top(vals, DEPTH)
                docs_at_rank = [ids[j] for j in top]
                if not training:
                    baseline_records.append({"dataset": name, "query": qid, "base": key,
                                             "method": "baseline", "budget": 0,
                                             **metrics(docs_at_rank, js, per_key["minilm"][top])})
                if key in BASES:
                    features = alignment_features(top, {k: v for k, v in per_key.items() if k != "minilm"}, key)
                    views[key].append((qid, docs_at_rank, features, grade_for(docs_at_rank, js), per_key["minilm"][top]))
    records, training_log = list(baseline_records), {}
    for key in BASES:
        tr = views[key][:len(train_ids)]
        configs = {}
        for scheme in ("global_pairwise", "boundary_uniform", "boundary_gain"):
            w, n, eligible, nonunit = fit([z[2] for z in tr], [z[3] for z in tr], scheme, args.seed)
            configs[scheme] = w
            training_log[f"{key}/{scheme}"] = {"pairs": n, "eligible_queries": eligible, "nonunit_weight_pairs": nonunit,
                                               "weights": w.tolist()}
        for qid, ds, x, y, frozen_reranker in views[key][len(train_ids):]:
            js = test[qid]
            for method, w in configs.items():
                values = x @ w
                for cap in BUDGETS:
                    indices, pairs = swap(values, cap)
                    new = [ds[j] for j in indices]
                    records.append({"dataset": name, "query": qid, "base": key,
                                    "method": method, "budget": cap, **metrics(new, js, frozen_reranker[indices]),
                                    "swaps": len(pairs),
                                    "promoted_positive": sum(y[j] > 0 for _, j in pairs),
                                    "evicted_positive": sum(y[i] > 0 for i, _ in pairs),
                                    "promoted_unjudged": sum(ds[j] not in js for _, j in pairs)})
                if method == "boundary_gain":
                    for cap in BUDGETS:
                        tail_order, tail_pairs = swap(values, cap, head=TAIL_START)
                        tail_docs = [ds[j] for j in tail_order]
                        records.append({"dataset": name, "query": qid, "base": key,
                                        "method": "boundary_gain_tail", "budget": cap,
                                        **metrics(tail_docs, js, frozen_reranker[tail_order]),
                                        "swaps": len(tail_pairs),
                                        "promoted_positive": sum(y[j] > 0 for _, j in tail_pairs),
                                        "evicted_positive": sum(y[i] > 0 for i, _ in tail_pairs),
                                        "promoted_unjudged": sum(ds[j] not in js for _, j in tail_pairs)})
                    indices = stable_top(values, DEPTH)
                    new = [ds[j] for j in indices]
                    records.append({"dataset": name, "query": qid, "base": key,
                                    "method": "full_rerank_boundary_gain", "budget": -1,
                                    **metrics(new, js, frozen_reranker[indices])})
            # Uses test qrels only for the explicit, non-deployable head-protected oracle.
            for cap in BUDGETS:
                idx, pairs = swap(y, cap)
                records.append({"dataset": name, "query": qid, "base": key,
                                "method": "oracle_labels", "budget": cap,
                                **metrics([ds[j] for j in idx], js, frozen_reranker[idx]),
                                "swaps": len(pairs)})
    print(f"{name}: {len(train_ids)} train, {len(test_ids)} test, {len(docs)} docs", flush=True)
    return records, {"corpus": len(docs), "train": len(train_ids), "test": len(test_ids),
                     "train_overlap_excluded": overlap, "training_grade_gt1_queries": sum(max(train[q].values()) > 1 for q in train_ids),
                     "training_splits": ["train", "dev"] if name == "nfcorpus" else ["train"],
                     "models": training_log,
                     "elapsed_seconds": round(time.monotonic() - started, 2)}


def aggregate(records, seed):
    groups = {}
    base = {}
    for r in records:
        groups.setdefault((r["dataset"], r["base"], r["method"], r["budget"]), []).append(r)
        if r["method"] == "baseline":
            base[(r["dataset"], r["base"], r["query"])] = r
    result = []
    for (ds, retriever, method, cap), rows in sorted(groups.items()):
        s = dict(dataset=ds, base=retriever, method=method, budget=cap, queries=len(rows))
        for m in ("ndcg10", "ndcg500", "downstream_ndcg10", "recall500", "set_gain500", "pool_recall2000",
                  "judged2000", "swaps", "promoted_positive", "evicted_positive",
                  "promoted_unjudged"):
            values = [r[m] for r in rows if m in r]
            if values:
                s[m] = float(np.mean(values))
        for m in ("recall500", "set_gain500", "downstream_ndcg10"):
            delta = np.array([r[m] - base[(ds, retriever, r["query"])][m] for r in rows])
            lo, hi = bootstrap(delta, seed)
            s.update({f"delta_{m}": float(delta.mean()), f"ci_low_{m}": float(lo),
                      f"ci_high_{m}": float(hi)})
        result.append(s)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=["nfcorpus", "scifact"])
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--retrieval-batch-size", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--train-cap", type=int, default=1200)
    p.add_argument("--test-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    cfg = json.loads(Path(__file__).with_name("models.json").read_text())
    data, manifest = [], {}
    for name in args.datasets:
        rr, mm = run_one(args.cache, name, args, cfg)
        data.extend(rr)
        manifest[name] = mm
    args.out.mkdir(exist_ok=True, parents=True)
    for file, rows in (("aggregate.csv", aggregate(data, args.seed)), ("per_query.csv", data)):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (args.out / file).open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    import importlib.metadata as metadata
    versions = {m: metadata.version(m) for m in ("numpy", "scipy", "scikit-learn", "onnxruntime", "tokenizers")}
    (args.out / "manifest.json").write_text(json.dumps({
        "datasets": manifest, "config": {k: v for k, v in vars(args).items() if k not in ("cache", "out")},
        "models": cfg, "archive_md5": {x: DATASETS[x] for x in args.datasets},
        "python": platform.python_version(), "platform": platform.machine(), "versions": versions,
        "candidate_budget": K, "retrieval_depth": DEPTH, "protected_head": HEAD, "tail_policy_protected_head": TAIL_START,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
