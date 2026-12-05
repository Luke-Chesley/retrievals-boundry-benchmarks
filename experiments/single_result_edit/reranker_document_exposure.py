"""Count where the selected MiniLM rows may also be read, without sharing raw text."""
import argparse
from collections import Counter
import json
from pathlib import Path

from bge_full_retail import unique_test
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets


def run(o):
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, titles, docs, _, _ = esci_inputs(o, cfg)
    test, total, duplicates = unique_test(o.cache, q)
    _, path = assets(o.cache)
    rt = Tokenizer.from_file(str(path))
    # Untruncated counts are upper bounds for actual truncated pair reads.
    rt.no_truncation()
    rows = {}
    for mode, source in [("promotion", "esci-reranker-document-token-edit.json"),
                         ("demotion", "esci-reranker-document-token-demote.json")]:
        j = json.loads(Path(__file__).with_name(source).read_text())
        rows[mode] = int(j["physical"][0]["parameter"][0])

    def counts(values):
        count = Counter()
        for off in range(0, len(values), 256):
            for x in rt.encode_batch(values[off:off + 256], add_special_tokens=False):
                count.update(set(x.ids) & set(rows.values()))
        return {k: count[v] for k, v in rows.items()}

    payload = {"selection_rows": rows, "catalog_titles": len(titles), "design_queries": len(q),
               "distinct_official_test_queries": len(test), "official_rows": total, "excluded_duplicates_or_overlap": duplicates,
               "titles_reading_row": counts(titles), "design_queries_reading_row": counts(q),
               "test_queries_reading_row": counts(test),
               "scope": "Untruncated independent tokenizer reads, not candidate-list serving frequencies. Includes the target title and does not verify score changes on other lists."}
    if o.served:
        from run import raw_vectors, top500, unit

        folder = o.cache / "models" / ("e5-" + cfg["revision"][:8])
        et = Tokenizer.from_file(str(folder / "tokenizer.json"))
        et.enable_truncation(max_length=128)
        et.enable_padding(pad_id=et.token_to_id("[PAD]"), pad_token="[PAD]")
        readers = {k: set() for k in rows}
        for off in range(0, len(titles), 256):
            for j, tokens in enumerate(rt.encode_batch(titles[off:off + 256], add_special_tokens=False)):
                have = set(tokens.ids)
                for k, row in rows.items():
                    if row in have:
                        readers[k].add(off + j)
        report = {k: {"queries_with_admitted_title": 0, "pairs_with_admitted_title": 0,
                      "queries_with_actual_pair_read": 0, "pairs_with_actual_pair_read": 0} for k in rows}
        rt.enable_truncation(max_length=128, strategy="longest_first")
        for off in range(0, len(test), 128):
            chunk = test[off:off + 128]
            vectors = unit(raw_vectors(str(folder / "model.onnx"), et, cfg, chunk, o.threads))
            best = top500(vectors @ docs.T)
            for query, ordered in zip(chunk, best):
                for k, row in rows.items():
                    current = readers[k].intersection(map(int, ordered))
                    if not current:
                        continue
                    report[k]["queries_with_admitted_title"] += 1
                    report[k]["pairs_with_admitted_title"] += len(current)
                    hits = sum(row in item.ids for item in rt.encode_batch([(query, titles[j]) for j in sorted(current)]))
                    report[k]["queries_with_actual_pair_read"] += int(hits > 0)
                    report[k]["pairs_with_actual_pair_read"] += int(hits)
        payload["exact_e5_top500_exposure"] = report
        payload["scope"] += " Exact E5 retrieval replay uses the unedited query tower; actual reads are checked after cross-encoder pair truncation, but are not re-scored."
    o.out.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-reranker-document-exposure.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--served", action="store_true")
    run(p.parse_args())
