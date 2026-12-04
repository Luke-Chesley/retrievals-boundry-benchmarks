"""Can two independently guarded affine channels jointly repair one selected miss?"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from affine_plateau import GAMMA, fit
from quantized_event_map import score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import PARAM, physical_beta, rank, raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    queries, docs, _, relevance, _, _ = data(o.cache)
    catalog = scalar_quantize(wands_embeddings(o.cache, queries, docs, o.threads)[1])
    external, _, _ = sample(o.cache, 32, 32, o.guard + o.audit + 50, test_offset=1650)
    seen = {normalized_query(s) for s in queries}
    extra = []
    for s in external["test"]["titles"]:
        key = normalized_query(s)
        if key not in seen:
            seen.add(key)
            extra.append(s)
    all_queries = queries + extra[:o.guard + o.audit]
    num_guardable = len(queries) + o.guard
    cfg = json.loads(Path("models.json").read_text())["e5"]
    base = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = base / "model.onnx"
    tk = Tokenizer.from_file(str(base / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    model = onnx.load(str(ckpt))
    param = {p.name: onnx.numpy_helper.to_array(p).copy() for p in model.graph.initializer if p.name in (PARAM, GAMMA)}

    def forward(ckpt_or_bytes):
        return raw_vectors(ckpt_or_bytes, tk, cfg, all_queries, o.threads)

    raw = forward(str(ckpt))
    original = codes(raw)
    pooled = unit(original[:len(queries)].astype(np.float32)) @ catalog.T
    maximum = np.abs(raw.astype(float)).max(axis=1)
    activation = (raw - param[PARAM]) / param[GAMMA]
    pool = sorted((i for i, s in enumerate(queries) if not held_out(s)),
                  key=lambda i: hashlib.sha256(("quant-plateau:" + normalized_query(queries[i])).encode()).digest())[32:]
    targets = []
    for i in pool:
        r = np.argsort(-pooled[i], kind="stable")
        for j in range(500, 520):
            if relevance[i].get(int(r[j])) == 3:
                targets.append((j + 1, i, int(r[j])))
                break
    rows = []
    for before, i, item in sorted(targets):
        scope = np.arange(num_guardable)
        protected = scope[scope != i]
        score = original[i].astype(np.float32) @ catalog.T
        advance = []
        for j in range(raw.shape[1]):
            if np.any(np.abs(raw[scope, j]) >= maximum[scope]):
                continue
            for step in (-1, 1):
                new = int(original[i, j]) + step
                if abs(new) >= 127:
                    continue
                raw_rank = rank(score + step * catalog[:, j], item)
                if raw_rank < rank(score, item):
                    advance.append((raw_rank, j, step, new))
        feasible = []
        for r, j, step, new in sorted(advance)[:o.scan]:
            params = fit(raw, original, maximum, activation, i, j, new, protected)
            if params is not None:
                feasible.append((r, j, step, params))
        combos = []
        for a, b in itertools.combinations(feasible, 2):
            r1, j, step1, x = a
            r2, k, step2, y = b
            if j == k or min(r1, r2) <= 500:
                continue  # Require a genuinely joint repair in this experiment.
            r = rank(score + step1 * catalog[:, j] + step2 * catalog[:, k], item)
            if r <= 500:
                combos.append((r, j, k, x, y, r1, r2))
        answer = {"rank_before": before, "positive_single_bin_candidates": len(advance), "feasible_individual_bin_steps": len(feasible),
                  "predict_joint_only_repairs": len(combos)}
        for r, j, k, x, y, r1, r2 in sorted(combos, key=lambda z: (z[0], -min(z[3][2], z[4][2])))[:3]:
            m = onnx.ModelProto()
            m.CopyFrom(model)
            patches = []
            for c, z in ((j, x), (k, y)):
                for name, delta in ((PARAM, z[0]), (GAMMA, z[1])):
                    _, actual = physical_beta(m, c, delta, name)
                    patches.append((c, name == GAMMA, actual))
            final = codes(forward(m.SerializeToString()))
            if not np.array_equal(final[protected], original[protected]):
                continue
            s = unit(final[i][None, :].astype(np.float32))[0] @ catalog.T
            if rank(s, item) <= 500:
                answer["physical"] = {"rank_after": rank(s, item), "predicted_individual_ranks": [r1, r2],
                                      "weights": patches, "protected_codes_unchanged": len(protected),
                                      "external_codes_changed": int(np.any(final[num_guardable:] != original[num_guardable:], axis=1).sum()),
                                      "target_moves": score_counts(stable_top(pooled[i], 500), stable_top(s, 500), relevance[i])}
                break
        print(json.dumps(answer), flush=True)
        rows.append(answer)
    output = {"limited_scan_per_target": o.scan, "external_guard": o.guard, "external_audit": len(all_queries) - num_guardable,
              "scope": "Retrospective joint-only rank repair across two distinct channels with one bin step each.", "targets": rows}
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/paired-affine-plateau.json"))
    p.add_argument("--guard", type=int, default=256)
    p.add_argument("--audit", type=int, default=500)
    p.add_argument("--scan", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
