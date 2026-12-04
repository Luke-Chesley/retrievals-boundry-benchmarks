"""Validate run coverage and invariants from the published per-query output."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from benchmark import BASES, BUDGETS


def verify(directory):
    path = directory / "per_query.csv.gz"
    opener = gzip.open if path.exists() else open
    if not path.exists():
        path = directory / "per_query.csv"
    with opener(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = defaultdict(dict)
    for row in rows:
        k = tuple(row[x] for x in ("dataset", "base", "query"))
        variant = (row["method"], int(row["budget"]))
        if variant in groups[k]:
            raise ValueError(f"Duplicate result: {k}, {variant}")
        groups[k][variant] = row
    expected = {("baseline", 0), ("full_rerank_boundary_gain", -1)} | {
        (method, cap) for cap in BUDGETS
        for method in ("global_pairwise", "boundary_uniform", "boundary_gain", "boundary_gain_tail", "oracle_labels")}
    for (ds, base, query), variants in groups.items():
        assert set(variants) == (expected if base in BASES else {("baseline", 0)})
        original = variants[("baseline", 0)]
        for (method, cap), row in variants.items():
            for f in ("ndcg10", "ndcg500", "recall500", "set_gain500",
                      "downstream_ndcg10", "pool_recall2000", "judged2000"):
                assert 0 <= float(row[f]) <= 1.00000001, (ds, query, method, f)
            assert row["pool_recall2000"] == original["pool_recall2000"]
            assert row["judged2000"] == original["judged2000"]
            if cap > 0:
                oracle = variants[("oracle_labels", cap)]
                assert float(row["set_gain500"]) <= float(oracle["set_gain500"]) + 1e-10
                assert row["ndcg10"] == original["ndcg10"]
                assert 0 <= int(row["swaps"]) <= cap
            if base in BASES and ds == "scifact" and method == "boundary_uniform":
                gained = variants[("boundary_gain", cap)]
                for f in ("ndcg500", "recall500", "set_gain500"):
                    assert math.isclose(float(row[f]), float(gained[f]), abs_tol=1e-10)
    for dataset, counts in manifest["datasets"].items():
        for base in ("bm25", "bge", "e5", "minilm"):
            assert sum(k[:2] == (dataset, base) for k in groups) == counts["test"]
    print(f"Validated {len(rows):,} fixed-pool per-query results across {len(manifest['datasets'])} datasets.")
    adapter_file = directory / "adapter_per_query.csv.gz"
    if adapter_file.exists():
        with gzip.open(adapter_file, "rt", newline="") as fp:
            adapter = list(csv.DictReader(fp))
        expected_adapter = {"baseline", "global_pairwise", "boundary_uniform", "boundary_gain",
                            "boundary_gain_fixed_pool_tail"}
        seen = defaultdict(dict)
        for r in adapter:
            key = (r["dataset"], r["base"], r["query"])
            assert r["method"] not in seen[key], (key, r["method"])
            seen[key][r["method"]] = r
        assert len(seen) == 2 * sum(v["test"] for v in manifest["datasets"].values())
        for key, variants in seen.items():
            assert set(variants) == expected_adapter
            orig = groups[key][("baseline", 0)]
            for f in ("ndcg10", "ndcg500", "recall500", "set_gain500", "pool_recall2000", "downstream_ndcg10"):
                assert math.isclose(float(variants["baseline"][f]), float(orig[f]), abs_tol=1e-6), (key, f)
            tail = variants["boundary_gain_fixed_pool_tail"]
            assert int(tail["swaps"]) <= 25
            assert int(tail["introduced_from_outside_old_2000"]) == 0
            assert math.isclose(float(tail["pool_recall2000"]), float(orig["pool_recall2000"]))
            assert math.isclose(float(tail["ndcg10"]), float(orig["ndcg10"]))
            for r in variants.values():
                assert (0 <= int(r["judged_relevant_from_outside_old_2000"]) <=
                        int(r["introduced_from_outside_old_2000"]) <= int(r["swaps"]) <= 500)
        print(f"Validated {len(adapter):,} adapter per-query results against frozen BGE and E5.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    verify(p.parse_args().directory)
