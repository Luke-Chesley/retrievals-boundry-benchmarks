"""Fixed-budget mixtures for the missed-pair retrieval experiment."""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark import DATASETS, DEPTH, K, TAIL_START, bootstrap, dataset, encode, grade_for, metrics, swap
from retriever_adapter import fit_adapter, fit_basis, mine, retrieve, select_queries

RATIOS = (0, 10, 25, 50, 100)
SEEDS = (1234, 1235, 1236)
STATS = ("ndcg10", "ndcg500", "downstream_ndcg10", "recall500", "set_gain500", "pool_recall2000")


def mix_pairs(ordinary, missed, missed_pct, seed):
    """Equal-size pools; retain original endpoints, and don't repeat a pair within a mix."""
    n = len(ordinary)
    if not n or len(missed) != n or not 0 <= missed_pct <= 100:
        raise ValueError("Expected equal-size nonempty pools and a percent in [0, 100]")
    k = (n * missed_pct + 50) // 100
    rng = np.random.default_rng(seed)
    miss_order = rng.permutation(n)
    ordinary_order = rng.permutation(n)
    selected_missed = missed[np.sort(miss_order[:k])]
    target_keys = {tuple(row[:3]) for row in selected_missed}
    remaining = [j for j in ordinary_order if tuple(ordinary[j, :3]) not in target_keys]
    selected = ordinary[sorted(remaining[:n - k])].copy()
    selected[:, 3] = 1.0
    return np.concatenate([selected, selected_missed]), k


def select(q, d, policy, base_ranking):
    if policy == "full":
        return retrieve(q, d), [None] * len(q)
    new, counts = [], []
    for qq, docs in zip(q, base_ranking):
        order, pairs = swap(d[docs] @ qq, 25, head=TAIL_START)
        new.append(docs[order])
        counts.append(len(pairs))
    return new, counts


def run(dataset_name, base, cfg, opts):
    ids, docs, qs, train, test, purged = dataset(opts.cache, dataset_name)
    tr, te = select_queries(qs, train, test, 1200, 1234)  # frozen split/sample across seeds
    txt = [qs[x] for x in tr + te]
    embeddings = {}
    for name in (base, "minilm"):
        embeddings[name] = (
            encode(opts.cache, name, cfg[name], txt, True, 40, opts.threads, 128, dataset_name),
            encode(opts.cache, name, cfg[name], docs, False, 40, opts.threads, 128, dataset_name),
        )
    q, d = embeddings[base]
    mq, md = embeddings["minilm"]
    qtr, qte = q[:len(tr)], q[len(tr):]
    mini_test = mq[len(tr):]
    rankings = retrieve(qtr, d)
    original_test = retrieve(qte, d)
    grades = [grade_for([ids[i] for i in rr], train[key]) for rr, key in zip(rankings, tr)]
    basis = fit_basis(qtr, 24)
    original_positions = np.full((len(tr), len(d)), -1, dtype=np.int16)
    for j, rr in enumerate(rankings):
        original_positions[j, rr] = np.arange(DEPTH)
    total, runs = [], {}

    def add(seed, ratio, policy, ranks, nums):
        for j, (key, current, number) in enumerate(zip(te, ranks, nums)):
            current_ids = [ids[x] for x in current]
            row = dict(dataset=dataset_name, base=base, seed=seed, missed_pct=ratio,
                       policy=policy, query=key, **metrics(current_ids, test[key], md[current] @ mini_test[j]))
            if number is not None:
                row["swaps"] = number
            total.append(row)

    add(0, -1, "frozen", original_test, [None] * len(te))
    for seed in SEEDS:
        ordinary, missed, pool_sizes = mine(rankings, grades, seed, 25000)
        runs[str(seed)] = {"mining": pool_sizes, "ratios": {}}
        for ratio in RATIOS:
            pairs, n_missed = mix_pairs(ordinary, missed, ratio, seed)
            qi, p, n = (pairs[:, j].astype(int) for j in range(3))
            rp, rn = original_positions[qi, p], original_positions[qi, n]
            effective = np.count_nonzero((rp >= K) & (rn >= TAIL_START) & (rn < K))
            w, loss = fit_adapter(qtr, d, basis, pairs, True, seed, 10)
            z = qte + (qte @ basis) @ w
            for policy in ("full", "tail25"):
                rr, nn = select(z, d, policy, original_test)
                add(seed, ratio, policy, rr, nn)
            runs[str(seed)]["ratios"][str(ratio)] = dict(
                total_pairs=len(pairs), explicitly_sampled_missed=n_missed,
                realized_cross_boundary_pairs=int(effective), nonunit_weights=int(np.count_nonzero(pairs[:, 3] != 1)),
                epoch_logistic_losses=loss)
        print(f"{dataset_name}/{base} seed={seed}: {len(ordinary)} pairs for each mixture", flush=True)
    return total, {"train_queries": len(tr), "test_queries": len(te), "excluded_overlap": purged, "runs": runs}


def summarize(rows):
    groups, frozen = defaultdict(lambda: defaultdict(list)), {}
    for r in rows:
        key = (r["dataset"], r["base"])
        if r["policy"] == "frozen":
            frozen[(*key, r["query"])] = r
        else:
            groups[(*key, r["policy"], r["missed_pct"])][r["query"]].append(r)
    output = []
    for (ds, base, policy, ratio), query_rows in sorted(groups.items()):
        standard = groups[(ds, base, policy, 0)]
        qids = sorted(query_rows)
        s = dict(dataset=ds, base=base, policy=policy, missed_pct=ratio,
                 queries=len(qids), seeds=len(SEEDS))
        for name in STATS:
            def means(group):
                return np.array([np.mean([r[name] for r in group[q]]) for q in qids])
            arr = means(query_rows)
            base_arr = np.array([frozen[(ds, base, q)][name] for q in qids])
            ctrl = means(standard)
            s[name] = float(arr.mean())
            for key, paired in (("frozen", arr - base_arr), ("ordinary", arr - ctrl)):
                lo, hi = bootstrap(paired, 1234)
                s[f"{name}_delta_{key}"] = float(paired.mean())
                s[f"{name}_lo_{key}"] = float(lo)
                s[f"{name}_hi_{key}"] = float(hi)
        s["mean_swaps"] = (float(np.mean([r["swaps"] for qq in query_rows.values() for r in qq]))
                           if policy == "tail25" else "")
        # Stability summary: compare matched training seeds rather than counting seeds as extra test queries.
        for seed in SEEDS:
            def mean_seed(group):
                return np.mean([next(r["set_gain500"] for r in group[q] if r["seed"] == seed) for q in qids])
            s[f"set_gain500_vs_ordinary_seed{seed}"] = float(mean_seed(query_rows) - mean_seed(standard))
        output.append(s)
    return output


def verify(rows, manifest):
    groups = defaultdict(dict)
    for r in rows:
        k = (r["dataset"], r["base"], r["query"])
        cond = (r["seed"], r["missed_pct"], r["policy"])
        assert cond not in groups[k]
        groups[k][cond] = r
    assert len(groups) == sum(x["test_queries"] for x in manifest.values())
    expected = {(0, -1, "frozen")} | {(s, r, p) for s in SEEDS for r in RATIOS for p in ("full", "tail25")}
    for _, rr in groups.items():
        assert set(rr) == expected
        before = rr[(0, -1, "frozen")]
        for v in rr.values():
            if v["policy"] == "tail25":
                assert 0 <= v["swaps"] <= 25 and v["ndcg10"] == before["ndcg10"]
                assert v["pool_recall2000"] == before["pool_recall2000"]
    print(f"Verified {len(rows):,} rows across {len(groups):,} retriever/query combinations.")


def csv_out(fp, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    wr = csv.DictWriter(fp, fields, lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--cache", type=Path, default=Path("cache"))
    arg.add_argument("--out", type=Path, default=Path("results/mixed"))
    arg.add_argument("--threads", type=int, default=6)
    arg.add_argument("--datasets", nargs="+", choices=DATASETS, default=["nfcorpus", "scifact"])
    opts = arg.parse_args()
    cfg = json.loads(Path(__file__).with_name("models.json").read_text())
    data, meta = [], {}
    for name in opts.datasets:
        for key in ("bge", "e5"):
            rr, mm = run(name, key, cfg, opts)
            data.extend(rr)
            meta[f"{name}/{key}"] = mm
    verify(data, meta)
    opts.out.mkdir(parents=True, exist_ok=True)
    with (opts.out / "aggregate.csv").open("w", newline="") as fp:
        csv_out(fp, summarize(data))
    with (opts.out / "per_query.csv.gz").open("wb") as fp:
        with gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
                csv_out(stream, data)
    (opts.out / "manifest.json").write_text(json.dumps({
        "seeds": SEEDS, "ratios": RATIOS, "train_query_sample_seed": 1234, "datasets": meta,
        "budget": 25000, "threads": opts.threads, "max_tokens": 128,
        "model_revisions": {k: cfg[k]["revision"] for k in ("bge", "e5", "minilm")},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
