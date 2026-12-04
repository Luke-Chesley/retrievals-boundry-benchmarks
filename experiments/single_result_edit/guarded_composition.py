"""Retrospective WANDS edits with external guard and disjoint transfer queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from quantized_event_map import events, score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import drift, physical_beta, raw_vectors, stable_top, top500, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, d, _, rel, _, _ = data(o.cache)
    _, doc = wands_embeddings(o.cache, q, d, o.threads)
    doc = scalar_quantize(doc)
    external, _, _ = sample(o.cache, 32, 32, max(o.guards) + o.test + 50, test_offset=1650)
    known = {normalized_query(s) for s in q}
    fresh = []
    for s in external["test"]["titles"]:
        k = normalized_query(s)
        if k not in known:
            fresh.append(s)
            known.add(k)
    train = fresh[:max(o.guards)]
    test = fresh[max(o.guards):max(o.guards) + o.test]
    if len(test) != o.test:
        raise ValueError("Not enough disjoint external strings")
    cfg = json.loads(Path("models.json").read_text())["e5"]
    model = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = model / "model.onnx"
    tk = Tokenizer.from_file(str(model / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    cohort = q + train + test

    def encode(model_or_bytes):
        return raw_vectors(model_or_bytes, tk, cfg, cohort, o.threads)

    raw = encode(str(ckpt))
    original = codes(raw)
    score = original[:len(q)].astype(np.float32) @ doc.T
    old = top500(score)
    independent = np.arange(len(q) + len(train), len(cohort))
    base = unit(original[independent].astype(np.float32)) @ doc.T
    base_rank = top500(base)
    output = {"index_documents": len(doc), "benchmark_queries": len(q), "test": len(test),
              "protocol": "Same normalized-disjoint ESCI test queries at every guard size; only WANDS judged top-500 changes used to select edits.",
              "levels": {}}

    def improves(c):
        # Disallow known Exact removals and net worsening of either judged counter.
        return c["Exact_removed"] == 0 and c["Irrelevant_added"] <= c["Irrelevant_removed"] and (
            c["Exact_added"] > 0 or c["Irrelevant_added"] < c["Irrelevant_removed"])

    for n in o.guards:
        guarded = len(q) + n
        candidates = []
        for i, j, sign, delta in events(raw[:guarded]):
            if i >= len(q):
                continue
            predicted = stable_top(score[i] + sign * doc[:, j], 500)
            c = score_counts(old[i], predicted, rel[i])
            if improves(c):
                candidates.append((i, j, delta, c))
        candidates.sort(key=lambda t: (-t[3]["Exact_added"], -(t[3]["Irrelevant_removed"] - t[3]["Irrelevant_added"]), t[3]["total_added"], abs(t[2])))
        patch = onnx.load(str(ckpt))
        used, cols, individual = set(), set(), {}
        stored = []
        final = original
        for i, j, delta, _ in candidates:
            if i in used or j in cols:
                continue
            single = onnx.load(str(ckpt))
            _, actual = physical_beta(single, j, delta)
            single_codes = codes(encode(single.SerializeToString()))
            if not np.array_equal(np.flatnonzero(np.any(single_codes[:guarded] != original[:guarded], axis=1)), [i]):
                continue
            physical = score_counts(old[i], stable_top(single_codes[i].astype(np.float32) @ doc.T, 500), rel[i])
            if not improves(physical):
                continue
            trial = onnx.ModelProto()
            trial.CopyFrom(patch)
            physical_beta(trial, j, actual)
            trial_codes = codes(encode(trial.SerializeToString()))
            expected = final[:guarded].copy()
            expected[i] = single_codes[i]
            if not np.array_equal(trial_codes[:guarded], expected):
                continue
            patch, final = trial, trial_codes
            used.add(i)
            cols.add(j)
            stored.append([j, float(actual)])
            individual[i] = physical
            if len(used) >= o.edits:
                break
        after = unit(final[independent].astype(np.float32)) @ doc.T
        unchanged = [j for j in range(guarded) if j not in used]
        level = {"guard_count_external": n, "accepted_weights": len(cols), "eligible_events": len(candidates), "stored_edits": stored,
                 "bitwise_unchanged_protected_codes": int(np.all(final[unchanged] == original[unchanged], axis=1).sum()),
                 "judgment_moves": {k: sum(c[k] for c in individual.values()) for k in
                                    ("Exact_added", "Exact_removed", "Irrelevant_added", "Irrelevant_removed", "total_added")},
                 "held_out_external": drift(base, after, base_rank, top500(after), np.arange(len(test)))}
        output["levels"][str(n)] = level
        print(json.dumps(level), flush=True)
    o.out.write_text(json.dumps(output, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/guarded-composition.json"))
    p.add_argument("--guards", type=int, nargs="+", default=[0, 128, 256])
    p.add_argument("--test", type=int, default=500)
    p.add_argument("--edits", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
