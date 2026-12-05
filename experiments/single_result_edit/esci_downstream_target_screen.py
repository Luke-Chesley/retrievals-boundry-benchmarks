"""Pre-screen which repairable-looking retrieval misses matter to a frozen reranker."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import BM25
from run import raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as verifier


def run(o):
    from tokenizers import Tokenizer
    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    q, titles, d, labels, groups = esci_inputs(o, cfg)
    f = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = f / "model.onnx"
    tk = Tokenizer.from_file(str(f / "tokenizer.json"))
    tk.enable_truncation(max_length=128)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    extra0, _, _ = sample(o.cache, 32, 32, 1074, test_offset=4000)
    known = {normalized_query(s) for s in q}
    guards = []
    for s in extra0["test"]["titles"]:
        k = normalized_query(s)
        if k not in known:
            guards.append(s)
            known.add(k)
            if len(guards) == 1024:
                break

    def token_sets(text, prefix):
        result = []
        for a in range(0, len(text), 256):
            result.extend(set(x.ids) for x in tk.encode_batch([prefix + s for s in text[a:a + 256]]))
        return result

    skip = set(tk.encode(cfg["query_prefix"]).ids)
    terms = token_sets(q + guards, cfg["query_prefix"])
    term_frequency = Counter(j for s in terms for j in s)
    all_title_terms = set().union(*token_sets(titles, cfg["doc_prefix"]))
    # Eligibility uses fit judgments and lexical presence only.
    exclude = skip if o.query_only else skip | all_title_terms
    allowed = {i for i in groups["fit"] if any(term_frequency[j] == 1 for j in terms[i] - exclude)}
    hits = []
    if allowed:
        ids = sorted(allowed)
        raw = raw_vectors(str(ckpt), tk, cfg, [q[i] for i in ids], o.threads)
        score = unit(raw) @ d.T
        for i, s in zip(ids, score):
            ranked = stable_top(s, 2200)
            missed = [(k, int(j)) for k, j in enumerate(ranked[500:2000], 501) if labels[i].get(j) == 3]
            if missed:
                hits.append((i, ranked[:500], missed[:o.misses]))
    if o.limit:
        hits = sorted(hits, key=lambda x: (x[2][0][0], x[0]))[:o.limit]
    if o.probe == "bm25":
        bm25 = BM25(titles)
    else:
        model, tok = assets(o.cache)
    rows = []
    for _, (i, initial, interested) in enumerate(hits):
        shortlist = np.r_[initial, [j for r, j in interested]]
        if o.probe == "bm25":
            logits = bm25([q[i]])[0, shortlist]
        else:
            logits, _ = verifier([(q[i], titles[j]) for j in shortlist], model, tok, o.threads, want_hidden=False)
        target0 = logits[:500]
        old_order = np.argsort(-target0, kind="stable")
        candidates = []
        for k, (base_rank, j) in enumerate(interested, 500):
            # Counterfactual: inject one candidate into the 500-candidate list
            # and displace only the original last retrieval candidate.
            visible = np.r_[np.arange(499), k]
            new_order = visible[np.argsort(-logits[visible], kind="stable")]
            new_rank = int(np.flatnonzero(new_order == k)[0]) + 1
            candidates.append({"first_stage_baseline_rank": base_rank, "counterfactual_reranked_rank": new_rank,
                               "enters_final_top10": new_rank <= 10})
        row = {"original_exact_top10": sum(labels[i].get(int(shortlist[j])) == 3 for j in old_order[:10]),
               "candidates": candidates}
        print(json.dumps(row), flush=True)
        rows.append(row)
    output = {"catalog": len(d), "fit_queries": len(groups["fit"]), "two_sided_eligible_queries": len(allowed),
              "eligible_queries_with_judged_miss": len(hits), "tested_known_missed_items": sum(len(t["candidates"]) for t in rows),
              "counterfactual_top10_items": sum(c["enters_final_top10"] for t in rows for c in t["candidates"]),
              "scope": "Public fit queries only, frozen second-stage scores from a common candidate union; no weights edited.",
              "cases": rows}
    if o.probe != "minilm":
        output["probe"] = o.probe
    if o.query_only:
        output["query_only_eligible_queries"] = output.pop("two_sided_eligible_queries")
        output["guard_definition"] = "Token absent from other query inputs only; fixed item index."
    if o.limit:
        output["selection_limit"] = o.limit
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-downstream-target-screen.json"))
    p.add_argument("--misses", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--query-only", action="store_true")
    p.add_argument("--probe", choices=["minilm", "bm25"], default="minilm")
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
