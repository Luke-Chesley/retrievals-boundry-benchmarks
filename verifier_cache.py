"""Resumable extraction of joint query–title vectors from the pinned MiniLM."""
import hashlib
from pathlib import Path
import time

import numpy as np

from benchmark import download
from ranker_expansion import CE_FILE, CE_ID, CE_REV

HIDDEN="/bert/pooler/activation/Tanh_output_0"
TOKENS=96
BATCH=48
BLOCK=1920


def assets(cache):
    folder=cache/"models"/f"ce-minilm-{CE_REV[:8]}"
    url=f"https://huggingface.co/{CE_ID}/resolve/{CE_REV}/"
    model,tok=folder/"ranker.onnx",folder/"tokenizer.json"
    download(url+CE_FILE,model)
    download(url+"tokenizer.json",tok)
    return model,tok


def signature(pairs,source):
    h=hashlib.sha256(Path(source).read_bytes())
    h.update(f"{TOKENS}:{BATCH}:{BLOCK}".encode())
    for q,d in pairs:
        for x in (q,d):
            h.update(hashlib.sha256(x.encode()).digest())
    return h.hexdigest()[:20]


def batches(pairs):
    order=sorted(range(len(pairs)),key=lambda i:(len(pairs[i][0])+len(pairs[i][1]),i))
    for offset in range(0,len(order),BLOCK):
        yield order[offset:offset+BLOCK]


def pair_batches(indices, isolated=()):
    """Keep the normal batch grouping; send selected examples in singleton batches."""
    selected=set(isolated)
    for at in range(0,len(indices),BATCH):
        ix=indices[at:at+BATCH]
        if not selected.intersection(ix):
            yield ix
        else:
            tail=[i for i in ix if i not in selected]
            if tail:
                yield tail
            for i in ix:
                if i in selected:
                    yield [i]


def prepare(model,tokpath,threads,want_hidden=True):
    """Load the pinned scorer once to reuse across independently batched lists."""
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
    source=str(model)
    names=["logits"]
    if want_hidden:
        trace=onnx.load(source)
        trace.graph.output.append(onnx.helper.make_tensor_value_info(HIDDEN,onnx.TensorProto.FLOAT,[None,384]))
        names.append(HIDDEN)
        source=trace.SerializeToString()
    runtime=ort.InferenceSession(source,sess_options=opts,providers=["CPUExecutionProvider"])
    tk=Tokenizer.from_file(str(tokpath))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    pad = next((name for name in ("[PAD]","<pad>") if tk.token_to_id(name) is not None), None)
    if pad is None:
        raise ValueError("No supported padding token in the cross-encoder tokenizer")
    tk.enable_padding(pad_id=tk.token_to_id(pad),pad_token=pad)
    return runtime,tk,names


def run(pairs,model,tokpath,threads,cache=None,want_hidden=True,isolate_indices=(),prepared=None):
    if cache is not None and isolate_indices:
        raise ValueError("Isolated pair outputs cannot reuse the standard-batching cache")
    runtime,tk,names=prepare(model,tokpath,threads,want_hidden) if prepared is None else prepared
    if len(names)!=1+want_hidden:
        raise ValueError("Prepared runtime and requested hidden-output mode disagree")
    feed_names=[i.name for i in runtime.get_inputs()]
    logits=np.empty(len(pairs),np.float32)
    hidden=np.empty((len(pairs),384),np.float32) if want_hidden else None
    tag=signature(pairs,model) if cache else None
    folder=cache/"esci"/"verifier-blocks" if cache else None
    if folder:
        folder.mkdir(exist_ok=True,parents=True)
    started=time.monotonic()
    for j,ids in enumerate(batches(pairs)):
        block=folder/f"{tag}-{j:04d}.npz" if folder else None
        if block and block.exists():
            with np.load(block,allow_pickle=False) as pack:
                logits[ids]=pack["logits"]
                if want_hidden:
                    hidden[ids]=pack["hidden"]
            continue
        for ix in pair_batches(ids, isolate_indices):
            rows=tk.encode_batch([pairs[i] for i in ix])
            input_={"input_ids":np.array([x.ids for x in rows],np.int64),
                    "attention_mask":np.array([x.attention_mask for x in rows],np.int64),
                    "token_type_ids":np.array([x.type_ids for x in rows],np.int64)}
            result=runtime.run(names,{name:input_[name] for name in feed_names})
            logits[ix]=result[0].reshape(-1)
            if want_hidden:
                hidden[ix]=result[1]
        if block:
            dest=block.with_suffix(".partial.npz")
            np.savez(dest,logits=logits[ids],hidden=hidden[ids] if want_hidden else np.zeros(0,np.float32))
            dest.replace(block)
            print(f"joint scores {min(len(pairs),(j+1)*BLOCK)}/{len(pairs)} ({time.monotonic()-started:.0f}s)",flush=True)
    return logits,hidden


def quantize_head(weight):
    low=min(0.,float(np.min(weight))); high=max(0.,float(np.max(weight)))
    scale=np.float32(max((high-low)/255,1e-12))
    zero=int(np.clip(np.rint(-low/scale),0,255))
    q=np.clip(np.rint(weight/scale+zero),0,255).astype(np.uint8)
    return q,scale,zero


def simulated_head(pairs,H,weight,bias):
    """Apply the existing dynamic activation matmul using cached encoder vectors."""
    w,ws,wz=quantize_head(weight)
    out=np.empty(len(pairs),np.float32)
    vint=w.astype(np.int32)-wz
    for block in batches(pairs):
        for at in range(0,len(block),BATCH):
            ix=block[at:at+BATCH]
            h=H[ix]
            lo=min(0.,float(h.min())); hi=max(0.,float(h.max()))
            scale=np.float32(max((hi-lo)/255,1e-12)); zero=int(np.clip(np.rint(-lo/scale),0,255))
            x=np.clip(np.rint(h/scale+zero),0,255).astype(np.int32)-zero
            out[ix]=(x@vint)*(scale*ws)+bias
    return out


def materialize(model,target,weight,bias):
    """Requantize the existing final affine layer; graph and encoder stay byte-identical."""
    import onnx
    m=onnx.load(str(model)); nm=onnx.numpy_helper
    names=("classifier.weight_quantized","classifier.weight_scale","classifier.weight_zero_point","classifier.bias")
    params={x.name:x for x in m.graph.initializer}
    keep=lambda: ([n.SerializeToString() for n in m.graph.node],
                  [n.SerializeToString() for n in m.graph.initializer if n.name not in names])
    fixed=keep()
    old=[nm.to_array(params[k]) for k in names]
    q,scale,zero=quantize_head(weight)
    values=[q.reshape(old[0].shape),np.full(old[1].shape,scale,np.float32),
            np.full(old[2].shape,zero,np.uint8),np.full(old[3].shape,bias,np.float32)]
    changed={}
    for k,x,new in zip(names,old,values):
        if x.shape!=new.shape or x.dtype!=new.dtype:
            raise ValueError(k)
        changed[k]=int((x!=new).sum())
        params[k].CopyFrom(nm.from_array(new,k))
    assert keep()==fixed
    onnx.checker.check_model(m)
    tmp=target.with_suffix(".partial.onnx")
    onnx.save(m,str(tmp))
    tmp.replace(target)
    return changed,(q.astype(np.float32)-zero)*scale
