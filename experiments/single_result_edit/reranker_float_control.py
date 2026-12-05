"""Compare the same scalar embedding dose in the published float MiniLM export."""
import tempfile
from pathlib import Path

import numpy as np

from benchmark import download
from ranker_expansion import CE_ID, CE_REV
from verifier_cache import TOKENS, run as rerank

FLOAT = "bert.embeddings.word_embeddings.weight"


def compare(o, pairs, at, tokenizer, quant_scale, byte_before, col, wrow, quant_margin):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer

    fpath = o.cache / "models" / f"ce-minilm-{CE_REV[:8]}" / "ranker-float.onnx"
    download(f"https://huggingface.co/{CE_ID}/resolve/{CE_REV}/onnx/model.onnx", fpath)
    base = onnx.load(str(fpath))
    model = onnx.ModelProto()
    model.CopyFrom(base)
    wp = next(p for p in base.graph.initializer if p.name == FLOAT)
    width = wp.dims[1]
    model.graph.input.append(helper.make_tensor_value_info("single_float_delta", TensorProto.FLOAT, [1, "time", width]))
    for i, n in enumerate(model.graph.node):
        if n.op_type == "Gather" and n.input[0] == FLOAT:
            name = n.output[0]
            n.output[0] = name + "_original"
            model.graph.node.insert(i+1, helper.make_node("Add", [n.output[0], "single_float_delta"], [name]))
            break
    else:
        raise ValueError("Float embedding Gather not found")
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = o.threads
    opts.inter_op_num_threads = 1
    engine = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    tk = Tokenizer.from_file(str(tokenizer))
    tk.enable_truncation(max_length=TOKENS, strategy="longest_first")
    x = tk.encode(*pairs[at])
    ids = np.asarray([x.ids], dtype=np.int64)
    loc = np.flatnonzero(ids[0] == wrow)
    if not len(loc):
        raise ValueError("Serving pair does not read the nominated token")
    delta = np.zeros((1, ids.shape[1], width), np.float32)
    inp = {"input_ids": ids, "attention_mask": np.asarray([x.attention_mask], np.int64),
           "token_type_ids": np.asarray([x.type_ids], np.int64), "single_float_delta": delta}
    inputs = {i.name: inp[i.name] for i in engine.get_inputs()}

    def logit(step):
        delta[0, loc, col] = np.float32(step * quant_scale)
        return float(engine.run(["logits"], inputs)[0].reshape(-1)[0])

    steps = np.arange(0, 256-byte_before, dtype=int)
    raw = np.asarray([logit(d) for d in steps])
    quant = np.asarray(quant_margin([(col, int(d)) for d in steps]))
    margins0, _ = rerank(pairs, fpath, tokenizer, o.threads, want_hidden=False)
    offset = 0.
    if o.demote:
        # Positive means that lowering the target's logit succeeded.
        order = np.argsort(-margins0, kind="stable")
        offset = float(margins0[order[10]])
    data = {"float_checkpoint": "onnx/model.onnx", "model_revision": CE_REV, "parameter": [wrow, col],
            "step_units": "same real embedding delta per byte step as the quantized export",
            "serving_pair_tokens": TOKENS, "nonnegative_steps_checked": int(len(steps)),
            "float_standard_rank": int(np.where(np.argsort(-margins0, kind="stable") == at)[0][0]+1),
            "float_increases_for_a_larger_demotion_step": int(np.count_nonzero(np.diff(raw) > 1e-7)),
            "quantized_increases_for_a_larger_demotion_step": int(np.count_nonzero(np.diff(quant) < -1e-7)),
            "float_target_singleton_score_before": float(raw[0]), "float_standard_cutoff_score": offset,
            "float_target_singleton_score_by_step": raw.tolist(),
            "quantized_target_margin_by_step": quant.tolist(), "physical": []}
    original = onnx.numpy_helper.to_array(wp).copy()
    for step in (o.float_steps or [93, 96, 135]):
        with tempfile.TemporaryDirectory(dir=o.cache) as temp:
            filename = Path(temp) / "edited-float.onnx"
            m = onnx.ModelProto()
            m.CopyFrom(base)
            weights = next(v for v in m.graph.initializer if v.name == FLOAT)
            arr = original.copy()
            arr[wrow, col] += np.float32(quant_scale * step)
            weights.CopyFrom(onnx.numpy_helper.from_array(arr, FLOAT))
            onnx.save(m, str(filename))
            y, _ = rerank(pairs, filename, tokenizer, o.threads, want_hidden=False)
        new_rank = int(np.where(np.argsort(-y, kind="stable") == at)[0][0]+1)
        data["physical"].append({"step_units": step, "stored_float_delta": float(arr[wrow,col]-original[wrow,col]),
                                 "target_new_rank": new_rank, "target_logit_delta": float(y[at]-margins0[at]),
                                 "other_scores_changed": int(np.count_nonzero(np.delete(y != margins0, at)))})
    return data
