"""Pick a target-passing byte value using disjoint external query-score guards."""
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from reranker_token_edit import BYTE, SCALE, instrument
from semantic_relevance import normalized_query
from verifier_cache import TOKENS


def compare(o, ranker, tok, pairs, query_keys, dose, minimum_physical, base_physical):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    import verifier_cache

    token, col = dose["parameter"]
    choices = dose["passing_steps"]
    minimum = int(dose["best_absolute_steps"][0]["stored_integer_step"])
    src = onnx.load(str(ranker))
    param = {w.name: onnx.numpy_helper.to_array(w) for w in src.graph.initializer if w.name in (BYTE,SCALE)}
    width = param[BYTE].shape[1]
    scale = float(param[SCALE].item())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = o.threads
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(instrument(src,width).SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    tk = Tokenizer.from_file(str(tok))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    row_ids = sorted(set(query_keys),key=lambda q:hashlib.sha256(("dose-fit:"+normalized_query(q)).encode()).digest())
    guard_q = set(row_ids[:len(row_ids)//2])
    guard = np.array([q in guard_q for q in query_keys],bool)
    shifts = np.empty((len(choices),len(pairs)),np.float32)
    for j,(q,title) in enumerate(pairs):
        encoded = tk.encode(q,title)
        ids = np.asarray([encoded.ids],dtype=np.int64)
        loc = np.flatnonzero(ids[0]==token)
        if not len(loc):
            raise ValueError("A reported exposure did not tokenize to the edited row")
        mask = np.asarray([encoded.attention_mask],dtype=np.int64)
        ty = np.asarray([encoded.type_ids],dtype=np.int64)
        delta = np.zeros((1,ids.shape[1],width),np.float32)
        given = {"input_ids":ids,"attention_mask":mask,"token_type_ids":ty,"word_byte_delta":delta}
        inp = {i.name:given[i.name] for i in s.get_inputs()}
        y0 = s.run(["logits"],inp)[0].reshape(-1)[0]
        for k,dose_value in enumerate(choices):
            delta[0,loc,col] = np.float32(dose_value*scale)
            y1 = s.run(["logits"],inp)[0].reshape(-1)[0]
            shifts[k,j] = y1-y0

    def stats(a):
        return {"pairs":int(len(a)), "changed":int(np.count_nonzero(a)),
                "mean_absolute_delta":float(np.mean(np.abs(a))),"max_absolute_delta":float(np.max(np.abs(a)))}
    by_mean = lambda i: (float(np.mean(np.abs(shifts[i,guard]))),
                         float(np.max(np.abs(shifts[i,guard]))),abs(choices[i]),choices[i])
    by_max = lambda i: (float(np.max(np.abs(shifts[i,guard]))),
                        float(np.mean(np.abs(shifts[i,guard]))),abs(choices[i]),choices[i])
    m = choices.index(minimum)
    if len(minimum_physical) != len(pairs):
        raise ValueError("Physical comparator and guard pool do not align")

    def replay(i):
        if choices[i] == minimum:
            return minimum_physical.copy()
        mod = onnx.ModelProto()
        mod.CopyFrom(src)
        weights = next(w for w in mod.graph.initializer if w.name==BYTE)
        arr = param[BYTE].copy()
        arr[token,col] = int(arr[token,col])+choices[i]
        weights.CopyFrom(onnx.numpy_helper.from_array(arr,BYTE))
        with tempfile.TemporaryDirectory(dir=o.cache) as t:
            edited = Path(t)/"guarded.onnx"
            onnx.save(mod,str(edited))
            vb = verifier_cache.BATCH
            verifier_cache.BATCH = 1
            try:
                a,_ = verifier_cache.run(pairs,edited,tok,o.threads,want_hidden=False)
            finally:
                verifier_cache.BATCH = vb
        # Compare against the original runtime, not the instrumented graph.
        return a-base_physical

    def report(i):
        physical = replay(i)
        return {"step":int(choices[i]),"fit":stats(physical[guard]),"heldout":stats(physical[~guard])}, bool(np.array_equal(physical,shifts[i]))

    winner = min(range(len(choices)),key=by_mean)
    guarded, match = report(winner)
    out = {"coordinate":[token,col],"fit_queries":len(guard_q),"heldout_queries":len(row_ids)-len(guard_q),
           "selection":"Minimize fit mean absolute singleton score change among already target-passing doses; fit max change and step magnitude break ties.",
           "fit_scores_by_step":[{"step":int(d),**stats(shifts[i,guard])} for i,d in enumerate(choices)],
           "minimum_step":{"step":minimum,"fit":stats(minimum_physical[guard]),"heldout":stats(minimum_physical[~guard])},
           "minimum_step_physical_matches_instrumented":bool(np.array_equal(minimum_physical,shifts[m])),
           "guard_selected":guarded,"guard_selected_physical_matches_instrumented":match}
    if o.guard_margin_record:
        import json
        ref = json.loads(o.guard_margin_record.read_text())["float_control"]
        if ref["parameter"] != [token,col]:
            raise ValueError("Target margin curve and guard rows are not aligned")
        margins = ref["quantized_target_margin_by_step"]
        feasible = [i for i,d in enumerate(choices) if margins[d] >= .03]
        for name,i in {
                "target_margin_003_then_mean":min(feasible,key=by_mean),
                "minimax_fit":min(range(len(choices)),key=by_max)}.items():
            case, matches = report(i)
            case["target_margin_from_aligned_screen"] = margins[choices[i]]
            case["physical_matches_instrumented"] = matches
            out[name] = case
    return out
