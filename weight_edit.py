"""Gradient-free direct editing of BGE/E5 query-tower ONNX parameters."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import bootstrap, dataset, encode, stable_top
from retriever_adapter import select_queries

WEIGHT = "encoder.layer.11.output.LayerNorm.weight"
BIAS = "encoder.layer.11.output.LayerNorm.bias"
MODELS = ("bge", "e5")
DATA = ("nfcorpus", "scifact")


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def layer_norm_parameters(model):
    final=model.graph.node[-1]
    if len(final.input)<=1 or not final.input[1].endswith(".output.LayerNorm.bias"):
        raise ValueError("The terminal ONNX operation is not an output LayerNorm bias")
    bias=final.input[1]
    return bias[:-len("bias")]+"weight",bias


def model_info(path, *, allow_zero=False):
    import onnx
    m = onnx.load(str(path))
    params = {p.name: p for p in m.graph.initializer}
    weight,bias=layer_norm_parameters(m)
    targets = [onnx.numpy_helper.to_array(params[k]).copy() for k in (weight,bias)]
    for k, op in ((weight, "Mul"), (bias, "Add")):
        matches = [n for n in m.graph.node if k in n.input]
        assert len(matches) == 1 and matches[0].op_type == op
    if not allow_zero:
        assert min(abs(targets[0])) > 1e-6
    assert m.graph.node[-1].input[1] == bias
    return m, params, targets


def forward_raw(path, tokenizer_path, config, texts, threads, *, return_normalized=False, batch_size=40):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    source=str(path)
    if return_normalized:
        import onnx
        model,_,(gamma,_)=model_info(path,allow_zero=True)
        weight,_=layer_norm_parameters(model)
        [mul]=[n for n in model.graph.node if weight in n.input]
        [input_name]=[name for name in mul.input if name!=weight]
        model.graph.output.append(onnx.helper.make_tensor_value_info(input_name,onnx.TensorProto.FLOAT,[None,None,len(gamma)]))
        source=model.SerializeToString()
    session = ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=128)
    pad_token = config.get("pad_token", "[PAD]")
    tok.enable_padding(pad_id=tok.token_to_id(pad_token), pad_token=pad_token)
    result = []
    normalized = []
    for i in range(0, len(texts), batch_size):
        batch = tok.encode_batch([config["query_prefix"] + t for t in texts[i:i + batch_size]])
        ids = np.asarray([b.ids for b in batch], dtype=np.int64)
        masks = np.asarray([b.attention_mask for b in batch], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids)}
        outs = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})
        def pool(hidden):
            return (hidden[:,0] if config["pooling"]=="cls" else
                    (hidden*masks[:,:,None]).sum(axis=1)/np.maximum(1,masks.sum(axis=1))[:,None]).astype(np.float32)
        result.append(pool(outs[0]))
        if return_normalized:
            normalized.append(pool(outs[-1]))
    result=np.concatenate(result)
    return (result,np.concatenate(normalized)) if return_normalized else result


def split(calibration):
    """Split only the non-test queries into fit and validation."""
    ordered = sorted(calibration, key=lambda x: hashlib.sha256(("weight-edit-v1:" + x).encode()).digest())
    n = min(200, len(ordered) // 4)
    return set(ordered[n:]), set(ordered[:n])


def evaluate(q, bundle, mask):
    q = l2(q[mask])
    labels = bundle["labels"][mask]
    order = np.argsort(-(q @ bundle["docs"].T), axis=1, kind="stable")[:, :500]
    top = np.take_along_axis(labels, order, axis=1)
    ideal = np.sort(labels, axis=1)[:, ::-1]
    gain = lambda x: np.exp2(x.astype(np.float32)) - 1
    take = gain(top)
    opt = gain(ideal[:, :500])
    disc = 1 / np.log2(np.arange(2, 12))
    return np.column_stack([
        take.sum(axis=1) / np.maximum(opt.sum(axis=1), 1),
        np.count_nonzero(top, axis=1) / np.maximum(np.count_nonzero(labels, axis=1), 1),
        (take[:, :10] @ disc) / np.maximum(opt[:, :10] @ disc, 1),
    ])


def direction(bundle):
    raw, doc, lab = bundle["raw"][bundle["fit"]], bundle["docs"], bundle["labels"][bundle["fit"]]
    qs = l2(raw)
    base = qs @ doc.T
    gain_dirs, bias_dirs = [], []
    for j, x in enumerate(base):
        order = stable_top(x, 2000)
        tail = order[250:500]
        outside = order[500:]
        best = sorted((i for i in outside if lab[j, i] > 0), key=lambda i: -lab[j, i])[:12]
        if not best:
            continue
        delta = []
        for p in best:
            neg = tail[lab[j, tail] < lab[j, p]]
            if len(neg):
                delta.append(doc[p] - doc[neg].mean(axis=0))
        if delta:
            d = np.mean(delta, axis=0)
            bias_dirs.append(d)
            gain_dirs.append(qs[j] * d)
    return np.mean(gain_dirs, axis=0), np.mean(bias_dirs, axis=0), raw.mean(axis=0), len(bias_dirs)


def edit_menu(gamma, beta, bundles):
    found = [direction(v) for v in bundles.values()]
    gdir, bdir, mu = [np.mean([z[i] for z in found], axis=0) for i in range(3)]
    gdir = np.clip(gdir / max(float(np.sqrt(np.mean(gdir ** 2))), 1e-12), -2.5, 2.5)
    norms = [np.linalg.norm(b["raw"][b["fit"]], axis=1).mean() for b in bundles.values()]
    rms = float(np.mean(norms))
    bdir = l2(bdir) * rms
    menu = {"identity": (gamma, beta)}
    for a in (.1, .25, .5, 1.):
        menu[f"gain_reset_{a:g}"] = ((1-a)*gamma + a, beta)
        menu[f"bias_reset_{a:g}"] = (gamma, (1-a)*beta)
        menu[f"mean_remove_{a:g}"] = (gamma, beta - a*mu)
    for a in (-.2, -.1, -.05, .05, .1, .2):
        menu[f"margin_gain_{a:g}"] = (gamma * np.exp(a*gdir), beta)
        menu[f"margin_bias_{a:g}"] = (gamma, beta + a*bdir)
    return menu, [z[3] for z in found]


def materialize(path, destination, gamma, beta):
    import onnx
    m, params, original = model_info(path,allow_zero=True)
    before = hashlib.sha256(m.graph.SerializeToString()).hexdigest()
    count = 0
    for key, new, old in zip(layer_norm_parameters(m), (gamma, beta), original):
        new = np.asarray(new, dtype=old.dtype)
        count += int(np.count_nonzero(new != old))
        params[key].CopyFrom(onnx.numpy_helper.from_array(new, key))
    assert before != hashlib.sha256(m.graph.SerializeToString()).hexdigest() if count else True
    onnx.checker.check_model(m)
    onnx.save(m, str(destination))
    return count


def one(base, cfg, opts):
    cfg0 = cfg[base]
    folder = opts.cache / "models" / (base+"-"+cfg0["revision"][:8])
    path, tok = folder / "model.onnx", folder / "tokenizer.json"
    _, _, (g0, b0) = model_info(path)
    bundles = {}
    for name in DATA:
        ids, docs, queries, tr, te, _ = dataset(opts.cache, name)
        trids, teids = select_queries(queries, tr, te, 1200, 1234)
        fit, val = split(trids)
        names = trids + teids
        texts = [queries[k] for k in names]
        data = encode(opts.cache, base, cfg0, docs, False, 40, opts.threads, 128, name)
        rpath = opts.cache / f"weight-edit-raw-{name}-{base}.npy"
        if rpath.exists():
            raw = np.load(rpath, allow_pickle=False)
        else:
            raw = forward_raw(path, tok, cfg0, texts, opts.threads)
            np.save(rpath, raw, allow_pickle=False)
        previously = encode(opts.cache, base, cfg0, texts, True, 40, opts.threads, 128, name)
        np.testing.assert_allclose(l2(raw), previously, atol=2e-6, rtol=2e-5)
        idx = {k: j for j, k in enumerate(ids)}
        labels = np.zeros((len(names), len(ids)), dtype=np.int8)
        for i, key in enumerate(names):
            for k, v in (tr if i < len(trids) else te)[key].items():
                if k in idx:
                    labels[i, idx[k]] = v
        bundles[name] = {"raw": raw, "norm_input": (raw - b0)/g0, "docs": data, "labels": labels,
                         "fit": np.array([k in fit for k in names]), "val": np.array([k in val for k in names]),
                         "test": np.arange(len(names)) >= len(trids), "texts": texts}
    menu, estimates = edit_menu(g0, b0, bundles)

    def scores(candidate, part):
        g, b = candidate
        return {name: evaluate(v["norm_input"]*g+b, v, v[part]) for name, v in bundles.items()}

    def pooled(result):
        return np.mean([x.mean(axis=0) for x in result.values()], axis=0)

    sv = pooled(scores(menu["identity"], "val"))
    val_metrics = {k: pooled(scores(v, "val")) for k, v in menu.items()}
    ok = lambda x: x[2] >= sv[2] - .005
    gain_candidates = sorted([k for k in menu if k.startswith(("gain_reset", "margin_gain"))],
                             key=lambda k: -val_metrics[k][0])[:3]
    bias_candidates = sorted([k for k in menu if k.startswith(("bias_reset", "mean_remove", "margin_bias"))],
                             key=lambda k: -val_metrics[k][0])[:3]
    for gname in gain_candidates:
        for bname in bias_candidates:
            key = gname + "+" + bname
            menu[key] = (menu[gname][0], menu[bname][1])
            val_metrics[key] = pooled(scores(menu[key], "val"))

    allowed = [k for k in menu if k != "identity" and ok(val_metrics[k])
               and val_metrics[k][0] >= sv[0] + .001]
    winner = max(allowed, key=lambda k: val_metrics[k][0]) if allowed else "identity"
    baseline = scores(menu["identity"], "test")
    items = {}
    for key in dict.fromkeys([winner, "gain_reset_0.1"]):
        newg, newb = menu[key]
        ckpt = opts.cache / f"weight-edit-{base}-{'selected' if key == winner else 'control'}.onnx"
        count = materialize(path, ckpt, newg, newb)
        final = scores(menu[key], "test")
        verified = []
        for name, v in bundles.items():
            probes = np.flatnonzero(v["test"])[:20]
            original_edited = forward_raw(ckpt, tok, cfg0, [v["texts"][j] for j in probes], opts.threads)
            fast = v["norm_input"][probes]*newg+newb
            diff = float(np.max(np.abs(original_edited-fast)))
            np.testing.assert_allclose(original_edited, fast, atol=2e-5, rtol=2e-5)
            verified.append(diff)
        items[key] = {"changed_checkpoint_values": count, "max_abs_checkpoint_replay_error": max(verified),
                      "gamma": newg.tolist(), "beta": newb.tolist(), "test": {}}
        for name, y in final.items():
            diff = y - baseline[name]
            each = {}
            for i, metric in enumerate(("set_gain500", "recall500", "ndcg10")):
                lo, hi = bootstrap(diff[:, i], 1234)
                each[metric] = dict(frozen=float(baseline[name][:,i].mean()), value=float(y[:,i].mean()),
                                    delta=float(diff[:,i].mean()), ci=[float(lo),float(hi)])
            items[key]["test"][name] = each
    return {"revision": cfg0["revision"], "winner": winner, "variants": len(menu),
            "query_only": True, "validation": {k: v.tolist() for k, v in val_metrics.items()},
            "order": ["set_gain500", "recall500", "ndcg10"],
            "fit_direction_queries": dict(zip(DATA, estimates)),
            "splits": {n: {p: int(v[p].sum()) for p in ("fit","val","test")} for n,v in bundles.items()},
            "outcomes": items}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("results/weight_edit"))
    ap.add_argument("--threads", type=int, default=6)
    opts = ap.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(Path(__file__).with_name("models.json").read_text())
    meta = {}
    for key in MODELS:
        meta[key] = one(key, cfg, opts)
        (opts.out/"metrics.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(key, meta[key]["winner"], meta[key]["outcomes"][meta[key]["winner"]]["test"], flush=True)
