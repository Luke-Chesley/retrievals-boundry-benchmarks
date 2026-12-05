"""Count where the selected MiniLM rows may also be read, without sharing raw text."""
import argparse
from collections import Counter
import json
from pathlib import Path

from bge_full_retail import unique_test
from token_two_sided_eligibility import esci_inputs
from verifier_cache import TOKENS, assets


def run(o):
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, titles, docs, _, _ = esci_inputs(o, cfg)
    test, total, duplicates = unique_test(o.cache, q)
    ranker, path = assets(o.cache)
    rt = Tokenizer.from_file(str(path))
    # Untruncated counts are upper bounds for actual truncated pair reads.
    rt.no_truncation()
    rows = {}
    for mode, source in [("promotion", "esci-reranker-document-token-edit.json"),
                         ("demotion", "esci-reranker-document-token-demote.json")]:
        j = json.loads(Path(__file__).with_name(source).read_text())
        rows[mode] = int(j["physical"][0]["parameter"][0])

    for recipe in o.extra_row:
        name, index = recipe.split("=", 1)
        if name in rows:
            raise ValueError("Row names must be unique")
        rows[name] = int(index)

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
               "scope": "Untruncated independent tokenizer counts include the target title and do not equal serving frequencies. Full-list ranking changes are not measured."}
    if o.guard_dose and not o.audit_patch:
        raise ValueError("Specify the passing-dose artifact with --audit-patch")
    if o.audit_patch and not o.served:
        raise ValueError("A score audit requires the served retrieval replay")
    if o.served:
        patch_pairs = []
        patch_query_keys = []
        patch_row = None
        if o.audit_patch:
            dose_artifact = json.loads(o.audit_patch.read_text())["dose_sweep"]
            dosage = dose_artifact["best_absolute_steps"][0]
            patch_row, col = dosage["parameter"]
            step = dosage["stored_integer_step"]
            if patch_row not in rows.values():
                raise ValueError("Include the patched byte row in --extra-row")
        import hashlib
        import numpy as np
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
        digest = hashlib.sha256(json.dumps([cfg["revision"], test], ensure_ascii=False).encode()).hexdigest()[:16]
        vector_file = o.cache / "esci" / f"reranker-external-query-vectors-{digest}.npy"
        if vector_file.is_file():
            queries_vec = np.load(vector_file, allow_pickle=False)
        else:
            queries_vec = unit(raw_vectors(str(folder / "model.onnx"), et, cfg, test, o.threads))
            pending = vector_file.with_suffix(".partial.npy")
            np.save(pending, queries_vec)
            pending.replace(vector_file)
        if len(queries_vec) != len(test):
            raise ValueError("Query vector cache does not match the audit pool")
        rt.enable_truncation(max_length=TOKENS, strategy="longest_first")
        payload["reranker_pair_token_limit"] = TOKENS
        for off in range(0, len(test), 128):
            chunk = test[off:off + 128]
            vectors = queries_vec[off:off+len(chunk)]
            best = top500(vectors @ docs.T)
            for query, ordered in zip(chunk, best):
                for k, row in rows.items():
                    current = readers[k].intersection(map(int, ordered))
                    if not current:
                        continue
                    report[k]["queries_with_admitted_title"] += 1
                    report[k]["pairs_with_admitted_title"] += len(current)
                    batch = [(query, titles[j]) for j in sorted(current)]
                    matches = [j for j, item in enumerate(rt.encode_batch(batch)) if row in item.ids]
                    report[k]["queries_with_actual_pair_read"] += int(bool(matches))
                    report[k]["pairs_with_actual_pair_read"] += len(matches)
                    if row == patch_row:
                        patch_pairs.extend(batch[j] for j in matches)
                        patch_query_keys.extend([query] * len(matches))
        payload["exact_e5_top500_exposure"] = report
        payload["scope"] += " Exact E5 retrieval replay uses the unedited query tower; actual reads are checked after cross-encoder pair truncation"
        if o.audit_patch:
            payload["scope"] += "."
            import onnx
            import tempfile
            import verifier_cache

            data = {"parameter": [patch_row, col], "stored_integer_step": step,
                    "pairs_replayed": len(patch_pairs), "distinct_queries_replayed": len(set(patch_query_keys)),
                    "score_scope": "Only actual patch readers under singleton reranking; this does not measure full-list rank or metrics."}
            if patch_pairs:
                model = onnx.load(str(ranker))
                name = "bert.embeddings.word_embeddings.weight_quantized"
                w = next(x for x in model.graph.initializer if x.name == name)
                vals = onnx.numpy_helper.to_array(w).copy()
                vals[patch_row,col] = int(vals[patch_row,col]) + step
                w.CopyFrom(onnx.numpy_helper.from_array(vals, name))
                with tempfile.TemporaryDirectory(dir=o.cache) as temp:
                    edited = Path(temp) / "edited-ranker.onnx"
                    onnx.save(model, str(edited))
                    original_batch = verifier_cache.BATCH
                    verifier_cache.BATCH = 1
                    try:
                        before, _ = verifier_cache.run(patch_pairs, ranker, path, o.threads, want_hidden=False)
                        after, _ = verifier_cache.run(patch_pairs, edited, path, o.threads, want_hidden=False)
                    finally:
                        verifier_cache.BATCH = original_batch
                delta = after - before
                data.update({"changed": int(np.count_nonzero(delta)), "decreased": int(np.count_nonzero(delta<0)),
                             "increased": int(np.count_nonzero(delta>0)), "median_delta": float(np.median(delta)),
                             "largest_increase": float(np.max(delta)), "largest_decrease": float(np.min(delta)),
                             "queries_with_any_changed_pair": len({q for q, d in zip(patch_query_keys, delta) if d != 0})})
            payload["physical_external_score_audit"] = data
            if o.guard_dose and patch_pairs:
                from reranker_guard_dose import compare
                payload["external_guard_dose_choice"] = compare(o, ranker, path, patch_pairs, patch_query_keys, dose_artifact, delta, before)
        else:
            payload["scope"] += ", but are not re-scored."
    o.out.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-reranker-document-exposure.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--served", action="store_true")
    p.add_argument("--extra-row", action="append", default=[])
    p.add_argument("--audit-patch", type=Path)
    p.add_argument("--guard-dose", action="store_true")
    p.add_argument("--guard-margin-record", type=Path)
    run(p.parse_args())
