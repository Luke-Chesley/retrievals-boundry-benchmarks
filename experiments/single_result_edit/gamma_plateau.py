"""Find one activation-modulated E5 LayerNorm scale weight that repairs an int8 miss."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from affine_plateau import GAMMA
from quantized_event_map import score_counts
from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import PARAM, physical_beta, rank, raw_vectors, stable_top, unit
from semantic_relevance import normalized_query, sample
from wands_transfer import data, held_out, wands_embeddings


def interval(value, z, scale, slope, margin=3e-7, cap=.002, levels=127):
    """Intersect signed one-weight intervals; rows with zero slope stay fixed."""
    maxval = scale * levels
    lo = np.maximum(-maxval, (z - .5) * scale) + margin - value
    hi = np.minimum(maxval, (z + .5) * scale) - margin - value
    nz = np.abs(slope) > 1e-14
    if np.any((lo[~nz] > 0) | (hi[~nz] < 0)):
        return None
    a, b = lo[nz] / slope[nz], hi[nz] / slope[nz]
    x = max(-cap, -cap if not a.size else np.minimum(a, b).max())
    y = min(cap, cap if not b.size else np.maximum(a, b).min())
    return (x, y) if x < y else None


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q, d, _, rel, _, _ = data(o.cache)
    _, emb = wands_embeddings(o.cache, q, d, o.threads)
    doc = scalar_quantize(emb)
    esc, _, _ = sample(o.cache, 32, 32, o.external + 30, test_offset=1650)
    known = {normalized_query(s) for s in q}
    external = []
    for s in esc["test"]["titles"]:
        key = normalized_query(s)
        if key not in known:
            known.add(key)
            external.append(s)
    cohort = q + external[:o.external]
    cfg = json.loads(Path("models.json").read_text())["e5"]
    models = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    ckpt = models / "model.onnx"
    tk = Tokenizer.from_file(str(models / "tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"), pad_token="[PAD]")
    graph = onnx.load(str(ckpt))
    param = {p.name: onnx.numpy_helper.to_array(p).copy() for p in graph.graph.initializer if p.name in (PARAM, GAMMA)}
    raw = raw_vectors(str(ckpt), tk, cfg, cohort, o.threads)
    code = codes(raw)
    mx = np.max(np.abs(raw.astype(float)), axis=1)
    derivative = (raw - param[PARAM]) / param[GAMMA]
    baseline = unit(code[:len(q)].astype(np.float32)) @ doc.T
    fit = sorted((i for i, s in enumerate(q) if not held_out(s)),
                 key=lambda i: hashlib.sha256(("quant-plateau:" + normalized_query(q[i])).encode()).digest())[32:]
    targets = []
    for i in fit:
        r = np.argsort(-baseline[i], kind="stable")
        for k in range(500, 520):
            if rel[i].get(int(r[k])) == 3:
                targets.append((k + 1, i, int(r[k])))
                break
    rows = []
    for before, i, item in sorted(targets):
        raw_score = code[i].astype(np.float32) @ doc.T
        row = {"rank_before": before, "levels": {}}
        for n in o.guards:
            if n > len(cohort) - len(q):
                continue
            ix = np.arange(len(q) + n)
            protect = ix[ix != i]
            fits = []
            for j in range(raw.shape[1]):
                val = raw[ix, j].astype(float)
                if np.any(abs(val) >= mx[ix]):
                    continue
                for step in range(-o.bins, o.bins + 1):
                    new = int(code[i, j]) + step
                    if not step or abs(new) >= 127 or rank(raw_score + step * doc[:, j], item) > 500:
                        continue
                    z = code[ix, j].astype(float)
                    z[i] = new
                    v = interval(val, z, mx[ix] / 127, derivative[ix, j])
                    if v is not None:
                        fits.append((v[1] - v[0], j, (v[1] + v[0]) / 2.))
            out = {"feasible_one_scale_intervals": len(fits)}
            for width, j, v in sorted(fits, reverse=True)[:4]:
                m = onnx.ModelProto()
                m.CopyFrom(graph)
                _, delta = physical_beta(m, j, v, GAMMA)
                after = codes(raw_vectors(m.SerializeToString(), tk, cfg, cohort, o.threads))
                if not np.array_equal(after[protect], code[protect]):
                    continue
                ss = unit(after[i][None, :].astype(np.float32))[0] @ doc.T
                target_rank = rank(ss, item)
                if target_rank > 500:
                    continue
                out["physical"] = {"rank_after": target_rank, "scale_coordinate": j, "scale_delta": delta,
                                   "protected_score_rows_bitwise_identical": len(protect),
                                   "target_moves": score_counts(stable_top(baseline[i], 500), stable_top(ss, 500), rel[i]),
                                   "unconstrained_external_queries": len(cohort) - len(ix),
                                   "unconstrained_external_codes_changed": int(np.any(after[len(ix):] != code[len(ix):], axis=1).sum())}
                break
            row["levels"][str(n)] = out
        print(json.dumps(row), flush=True)
        rows.append(row)
    output = {"scope": "Fixed WANDS int8 index, all other WANDS query codes guarded, one final LayerNorm scale float.",
              "max_bins": o.bins, "external": len(cohort) - len(q), "targets": rows}
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/gamma-plateau.json"))
    p.add_argument("--external", type=int, default=750)
    p.add_argument("--guards", type=int, nargs="+", default=[0, 128, 256, 500])
    p.add_argument("--bins", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
