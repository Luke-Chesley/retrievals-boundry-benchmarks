"""Try one quantized MiniLM input-embedding byte on a known reranker miss."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import rank, raw_vectors, stable_top, unit
from token_embedding_edit import WORD
from token_two_sided_eligibility import esci_inputs
from verifier_cache import assets, run as rerank

BYTE = "bert.embeddings.word_embeddings.weight_quantized"
SCALE = "bert.embeddings.word_embeddings.weight_scale"
WORD_NODE = "/bert/embeddings/word_embeddings/Gather_output_0_DequantizeLinear"


def instrument(model, width):
    import onnx
    from onnx import TensorProto, helper

    m = onnx.ModelProto()
    m.CopyFrom(model)
    m.graph.input.append(helper.make_tensor_value_info("word_byte_delta", TensorProto.FLOAT, ["batch", "time", width]))
    for i, n in enumerate(m.graph.node):
        if n.name == WORD_NODE:
            old = n.output[0]
            n.output[0] = old + "_unchanged"
            m.graph.node.insert(i + 1, helper.make_node("Add", [n.output[0], "word_byte_delta"], [old]))
            break
    else:
        raise ValueError("Word dequantization node not found")
    onnx.checker.check_model(m)
    return m


def run(o):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer

    o.model = "e5"
    cfg = json.loads(Path("models.json").read_text())["e5"]
    queries, titles, docs, rel, _ = esci_inputs(o, cfg)
    root = Path(__file__).parent
    edit = json.loads((root / "token-embedding-esci-deep-both-sides.json").read_text())["targets"][1]
    patch = edit["physical"][0]
    _, col = patch["token_row_and_coordinate"]
    wrow = patch["token_row_and_coordinate"][0]
    e5 = o.cache / "models" / ("e5-" + cfg["revision"][:8])
    retriever = e5 / "model.onnx"
    tok = Tokenizer.from_file(str(e5 / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    [i] = np.flatnonzero([wrow in tok.encode(cfg["query_prefix"] + s).ids for s in queries])
    model = onnx.load(str(retriever))
    embed = next(x for x in model.graph.initializer if x.name == WORD)
    emb = onnx.numpy_helper.to_array(embed).copy()
    emb[wrow, col] += np.float32(patch["stored_delta"])
    embed.CopyFrom(onnx.numpy_helper.from_array(emb, WORD))
    raw0 = unit(raw_vectors(str(retriever), tok, cfg, [queries[i]], o.threads))[0]
    raw1 = unit(raw_vectors(model.SerializeToString(), tok, cfg, [queries[i]], o.threads))[0]
    target = int(stable_top(raw0 @ docs.T, edit["rank_before"])[-1])
    assert rel[i].get(target) == 3
    retrieved = stable_top(raw1 @ docs.T, 500)
    at = int(np.flatnonzero(retrieved == target)[0])
    pairs = [(queries[i], titles[j]) for j in retrieved]
    ckpt, tokenizer = assets(o.cache)
    rt = Tokenizer.from_file(str(tokenizer))
    rt.enable_truncation(max_length=128, strategy="longest_first")
    rt.enable_padding(pad_id=rt.token_to_id("[PAD]"), pad_token="[PAD]")
    qwords = set(rt.encode(queries[i]).ids) - {x for x in (rt.token_to_id("[PAD]"), rt.token_to_id("[CLS]"), rt.token_to_id("[SEP]"), rt.token_to_id("[UNK]")) if x is not None}
    if wrow not in qwords:
        raise ValueError("The reranker tokenizer does not read the retriever's target token row")

    src = onnx.load(str(ckpt))
    params = {p.name: onnx.numpy_helper.to_array(p) for p in src.graph.initializer if p.name in (BYTE, SCALE)}
    table = params[BYTE]
    scale = float(params[SCALE].item())
    width = table.shape[1]
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = o.threads
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(instrument(src, width).SerializeToString(), sess_options=opt, providers=["CPUExecutionProvider"])
    wanted = {v.name for v in session.get_inputs()}
    baseline, _ = rerank(pairs, ckpt, tokenizer, o.threads, want_hidden=False)
    group = stable_top(baseline, 10)
    tenth = int(group[-1])
    contrast = [pairs[at], pairs[tenth]]

    def logits(pair_specs, specs):
        rows = rt.encode_batch([pair for _ in specs for pair in pair_specs])
        ids = np.asarray([r.ids for r in rows], dtype=np.int64)
        am = np.asarray([r.attention_mask for r in rows], dtype=np.int64)
        ty = np.asarray([r.type_ids for r in rows], dtype=np.int64)
        delta = np.zeros((*ids.shape, width), dtype=np.float32)
        for j, spec in enumerate(specs):
            changes = spec if isinstance(spec, list) else [spec]
            for c, value in changes:
                for offset in range(len(pair_specs)):
                    i = j * len(pair_specs) + offset
                    delta[i, np.flatnonzero(ids[i] == wrow), c] = scale * value
        input_map = {"input_ids": ids, "attention_mask": am, "token_type_ids": ty, "word_byte_delta": delta}
        return session.run(["logits"], {k: v for k, v in input_map.items() if k in wanted})[0].reshape(-1, len(pair_specs))

    # A mixed-context directional screen only proposes bytes. Each shortlisted
    # direction is next checked in its own unchanged two-pair batch.
    nominations = []
    for start in range(0, width, 16):
        specs = []
        for c in range(start, min(start + 16, width)):
            old = int(table[wrow, c])
            step_plus, step_minus = min(8, 255 - old), -min(8, old)
            specs += [(c, step_plus), (c, step_minus)]
        z = logits(contrast, specs)
        gaps = z[:, 0] - z[:, 1]
        for j in range(0, len(specs), 2):
            if gaps[j] >= gaps[j + 1]:
                nominations.append((float(gaps[j] - gaps[j + 1]), specs[j][0], 1))
            else:
                nominations.append((float(gaps[j + 1] - gaps[j]), specs[j + 1][0], -1))
    proposals = []
    for signal, c, sign in sorted(nominations, reverse=True)[:o.proposals]:
        old = int(table[wrow, c])
        limit = min(255 - old if sign > 0 else old, o.cap)
        for mag in sorted({min(limit, k) for k in [8, 24, 64, limit]} - {0}):
            point = logits(contrast, [(c, sign * mag)])[0]
            proposals.append((float(point[0] - point[1]), c, sign * mag, signal))
    output = {"scope": "Existing quantized word-table bytes in one MiniLM row, with the first-stage candidate set fixed after the separate E5 repair.",
              "original_reranker_rank": rank(baseline, at), "original_target_minus_cutoff": float(baseline[at] - baseline[tenth]),
              "screened_columns": width, "two_pair_proposals_checked": len(proposals), "physical": []}
    def replay(changes):
        m = onnx.ModelProto()
        m.CopyFrom(src)
        weights = next(x for x in m.graph.initializer if x.name == BYTE)
        w = table.copy()
        for c, dv in changes:
            w[wrow, c] = int(w[wrow, c]) + dv
        weights.CopyFrom(onnx.numpy_helper.from_array(w, BYTE))
        # Run the actual physical checkpoint using the same verifier batching.
        import tempfile
        with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
            p = Path(tmp) / "ranker.onnx"
            onnx.save(m, str(p))
            after, _ = rerank(pairs, p, tokenizer, o.threads, want_hidden=False)
        r = rank(after, at)
        return {"actual_rank": r, "target_top10": r <= 10,
                "other_pair_scores_changed": int(np.count_nonzero(np.delete(baseline != after, at)))}

    for margin, c, dv, signal in sorted(proposals, reverse=True)[:o.physical]:
        row = {"parameter": [wrow, c], "stored_integer_step": dv, "screened_two_pair_margin": margin}
        row.update(replay([(c, dv)]))
        output["physical"].append(row)
        print(json.dumps(row), flush=True)

    if o.beam:
        columns = {}
        for margin, c, dv, _ in sorted(proposals, reverse=True):
            columns.setdefault(c, dv)
        columns = list(columns.items())[:10]
        beam = [(float("-inf"), tuple())]
        output["bounded_same_row_combinations"] = []
        for k in range(1, min(8, len(columns)) + 1):
            pool = set()
            for _, chosen in beam:
                used = {c for c, _ in chosen}
                for c, dv in columns:
                    if c not in used:
                        pool.add(tuple(sorted((*chosen, (c, dv)))))
            solved = []
            for recipe in sorted(pool):
                pred = logits(contrast, [list(recipe)])[0]
                solved.append((float(pred[0] - pred[1]), recipe))
            beam = sorted(solved, key=lambda z: (-z[0], z[1]))[:3]
            if k in (2, 4, 8):
                margin, best = beam[0]
                row = {"weights": [[wrow, int(c), int(dv)] for c, dv in best], "bytes": k,
                       "screened_two_pair_margin": margin, "proposals_in_round": len(pool)}
                row.update(replay(best))
                output["bounded_same_row_combinations"].append(row)
                print(json.dumps(row), flush=True)
    o.out.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/single_result_edit/esci-reranker-token-edit.json"))
    p.add_argument("--proposals", type=int, default=16)
    p.add_argument("--physical", type=int, default=4)
    p.add_argument("--beam", action="store_true")
    p.add_argument("--cap", type=int, default=96)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
