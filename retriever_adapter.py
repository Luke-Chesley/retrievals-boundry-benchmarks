"""Train a query-side dense retrieval adapter on mined pairs, then re-retrieve."""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmark import (DATASETS, DEPTH, K, TAIL_START, aggregate, bootstrap,
                       dataset, encode, grade_for, metrics, normalized_gain, stable_top, swap)

METHODS = ("global_pairwise", "boundary_uniform", "boundary_gain")


def select_queries(queries, train, test, cap, seed):
    usable = sorted(q for q, labels in train.items() if any(v > 0 for v in labels.values()))
    graded = [q for q in usable if max(train[q].values()) > 1]
    rng = np.random.default_rng(seed)
    if len(usable) > cap:
        keep = sorted(rng.choice(graded, cap, replace=False)) if len(graded) > cap else graded
        remaining = sorted(set(usable) - set(keep))
        usable = sorted(keep + rng.choice(remaining, cap - len(keep), replace=False).tolist())
    tests = sorted(q for q, labels in test.items() if any(v > 0 for v in labels.values()))
    assert not set(usable) & set(tests)
    normal = lambda x: " ".join(queries[x].casefold().split())
    assert not {normal(x) for x in usable} & {normal(x) for x in tests}
    return usable, tests


def retrieve(q, d, depth=DEPTH, batch_size=24):
    return [stable_top(row, depth)
            for i in range(0, len(q), batch_size)
            for row in q[i:i + batch_size] @ d.T]


def mine(rankings, label_rows, seed, cap=25000, pairs_per_positive=12):
    """Emit (train query index, preferred document, lower-grade document, gain gap)."""
    standard, boundary = [], []
    for j, (docs, grades) in enumerate(zip(rankings, label_rows)):
        gains = normalized_gain(grades)
        for p in np.flatnonzero(grades > 0):
            lower = np.flatnonzero(grades < grades[p])
            inside = lower[(lower >= TAIL_START) & (lower < K)] if p >= K else np.empty(0, dtype=int)
            for dest, eligible in ((standard, lower), (boundary, inside)):
                for n in np.random.default_rng(seed + j * DEPTH + int(p)).choice(
                        eligible, size=min(pairs_per_positive, len(eligible)), replace=False):
                    dest.append((j, int(docs[p]), int(docs[n]), float(gains[p] - gains[n])))
    if not boundary or not standard:
        raise ValueError("No train pairs for one of the arms")
    # Pair-count matched training; within the boundary arms use identical pair IDs and order.
    count = min(len(standard), len(boundary), cap)
    def sample(pairs):
        idx = np.sort(np.random.default_rng(seed).choice(len(pairs), count, replace=False))
        return np.asarray(pairs)[idx]
    return sample(standard), sample(boundary), {"global_before_cap": len(standard),
                                               "boundary_before_cap": len(boundary),
                                               "pairs_per_arm": count}


def fit_basis(q, rank):
    """Fixed train-only uncentered SVD basis and global projection scale."""
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    basis = vt[:rank].T
    rms = np.sqrt(np.mean(np.sum((q @ basis) ** 2, axis=1)))
    return (basis / max(float(rms), 1e-6)).astype(np.float32)


def fit_adapter(q, d, basis, pairs, use_gain, seed, epochs=10, batch=256):
    """q' = q + (qP)W. Train W with weighted logistic loss on query/doc margins."""
    qi, pos, neg = (pairs[:, j].astype(np.int64) for j in range(3))
    wt = pairs[:, 3].astype(np.float32) if use_gain else np.ones(len(pairs), dtype=np.float32)
    wt /= wt.mean()
    z = q @ basis
    weight = np.zeros((basis.shape[1], d.shape[1]), dtype=np.float32)
    mom = np.zeros_like(weight)
    sq = np.zeros_like(weight)
    rng = np.random.default_rng(seed)
    step, history = 0, []
    for _ in range(epochs):
        perm = rng.permutation(len(pairs))
        recent = []
        for start in range(0, len(perm), batch):
            ix = perm[start:start + batch]
            qix = qi[ix]
            delta = d[pos[ix]] - d[neg[ix]]
            qp = q[qix] + z[qix] @ weight
            margin = 10 * np.sum(qp * delta, axis=1)
            recent.append(float(np.mean(wt[ix] * np.logaddexp(0, -margin))))
            coeff = -10 * wt[ix] * expit(-margin) / len(ix)
            grad = z[qix].T @ (coeff[:, None] * delta) + .04 * weight
            step += 1
            mom = .9 * mom + .1 * grad
            sq = .999 * sq + .001 * grad * grad
            weight -= .002 * (mom / (1 - .9 ** step)) / (np.sqrt(sq / (1 - .999 ** step)) + 1e-8)
        history.append(float(np.mean(recent)))
    assert np.isfinite(weight).all()
    return weight, history


def one(name, base, options, cfg):
    ids, docs, queries, train, test, purged = dataset(options.cache, name)
    tr, te = select_queries(queries, train, test, options.train_cap, options.seed)
    q = encode(options.cache, base, cfg[base], [queries[x] for x in tr + te], True,
               options.batch_size, options.threads, options.max_tokens, name)
    d = encode(options.cache, base, cfg[base], docs, False, options.batch_size,
               options.threads, options.max_tokens, name)
    mini_q = encode(options.cache, "minilm", cfg["minilm"], [queries[x] for x in tr + te], True,
                    options.batch_size, options.threads, options.max_tokens, name)
    mini_d = encode(options.cache, "minilm", cfg["minilm"], docs, False, options.batch_size,
                    options.threads, options.max_tokens, name)
    qtr, qte = q[:len(tr)], q[len(tr):]
    mined = retrieve(qtr, d)
    grades = [grade_for([ids[i] for i in docs_ranked], train[key])
              for docs_ranked, key in zip(mined, tr)]
    std, missed, n = mine(mined, grades, options.seed, options.pair_cap)
    n.update(train_queries=len(tr), test_queries=len(te), purge=purged,
             graded_gap_pairs=int(np.count_nonzero(missed[:, 3] != 1)),
             boundary_queries=int(len(np.unique(missed[:, 0]))), objectives={})
    basis = fit_basis(qtr, options.rank)
    projections = {"baseline": qte}
    for method in METHODS:
        pairs = std if method == "global_pairwise" else missed
        weight, history = fit_adapter(qtr, d, basis, pairs, method == "boundary_gain",
                                      options.seed, options.epochs)
        projections[method] = qte + (qte @ basis) @ weight
        n["objectives"][method] = {"epoch_logistic_losses": history,
                                    "adapter_frobenius_norm": float(np.linalg.norm(weight))}
    rows = []
    baseline = retrieve(qte, d)
    for method, emb in projections.items():
        ranks = baseline if method == "baseline" else retrieve(emb, d)
        for j, (key, current, original) in enumerate(zip(te, ranks, baseline)):
            fixed_q = mini_q[len(tr) + j]
            outcome = metrics([ids[x] for x in current], test[key], mini_d[current] @ fixed_q)
            inserted = set(current[:K]) - set(original[:K])
            full_pool = set(original)
            beyond = inserted - full_pool
            rows.append({"dataset": name, "query": key, "base": base,
                         "method": method, "budget": 0 if method == "baseline" else -1,
                         **outcome, "swaps": len(inserted),
                         "introduced_from_outside_old_2000": len(beyond),
                         "judged_relevant_from_outside_old_2000": sum(test[key].get(ids[x], 0) > 0 for x in beyond)})
            if method == "boundary_gain":
                values = d[original] @ emb[j]
                indices, pairs = swap(values, 25, head=TAIL_START)
                selected = original[indices]
                rows.append({"dataset": name, "query": key, "base": base,
                             "method": "boundary_gain_fixed_pool_tail", "budget": 25,
                             **metrics([ids[x] for x in selected], test[key], mini_d[selected] @ fixed_q),
                             "swaps": len(pairs), "introduced_from_outside_old_2000": 0,
                             "judged_relevant_from_outside_old_2000": 0})
    print(f"{name}/{base}: {len(tr)} train, {len(te)} test; {n['pairs_per_arm']} matched pairs, "
          f"{n['graded_gap_pairs']} non-unit graded boundary weights", flush=True)
    return rows, n


def write_results(out, rows, config, seed):
    out.mkdir(exist_ok=True, parents=True)
    sums = aggregate(rows, seed)
    # Attach a direct paired comparison against the count-matched global adapter.
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["dataset"], r["base"], r["method"])][r["query"]] = r
    for row in sums:
        rr = groups[(row["dataset"], row["base"], row["method"])]
        global_ = groups[(row["dataset"], row["base"], "global_pairwise")]
        row["mean_outside_old_2000"] = float(np.mean([x["introduced_from_outside_old_2000"] for x in rr.values()]))
        row["total_relevant_from_outside_old_2000"] = sum(x["judged_relevant_from_outside_old_2000"] for x in rr.values())
        for key in ("set_gain500", "recall500"):
            paired = np.array([rr[q][key] - global_[q][key] for q in sorted(rr)])
            lo, hi = bootstrap(paired, seed)
            row[f"delta_vs_global_{key}"] = float(paired.mean())
            row[f"ci_low_vs_global_{key}"] = float(lo)
            row[f"ci_high_vs_global_{key}"] = float(hi)

    def write(f, items):
        fields = list(dict.fromkeys(k for row in items for k in row))
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)

    with (out / "adapter_aggregate.csv").open("w", newline="") as fp:
        write(fp, sums)
    with (out / "adapter_per_query.csv.gz").open("wb") as fp:
        with gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
                write(text, rows)
    (out / "adapter_manifest.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=["nfcorpus", "scifact"])
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--train-cap", type=int, default=1200)
    p.add_argument("--pair-cap", type=int, default=25000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--seed", type=int, default=1234)
    opts = p.parse_args()
    cfg = json.loads(Path(__file__).with_name("models.json").read_text())
    rows, counts = [], {}
    for ds in opts.datasets:
        for base in ("bge", "e5"):
            rr, mm = one(ds, base, opts, cfg)
            rows.extend(rr)
            counts[f"{ds}/{base}"] = mm
    options = {k: v for k, v in vars(opts).items() if k not in ("cache", "out")}
    write_results(opts.out, rows, {"config": options, "datasets": counts,
                                  "model_revisions": {k: cfg[k]["revision"] for k in ("bge", "e5", "minilm")}},
                  opts.seed)


if __name__ == "__main__":
    main()
