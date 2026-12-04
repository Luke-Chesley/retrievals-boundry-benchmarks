"""Trace real pair activations and intervene in a pinned public MiniLM ONNX model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, batches, run as cached_run, TOKENS, BATCH
from verifier_challenge import fixture


def weights(m):
    from onnx.numpy_helper import to_array
    p={i.name:to_array(i) for i in m.graph.initializer if i.name.startswith("classifier.")}
    w=p["classifier.weight_quantized"]
    ws=p["classifier.weight_scale"].item()
    zp=p["classifier.weight_zero_point"].item()
    return (w.reshape(-1).astype(np.float32)-zp)*ws, float(p["classifier.bias"].item())


def set_head_mask(m,ids):
    from onnx.numpy_helper import from_array, to_array
    pp={a.name:a for a in m.graph.initializer}
    w=pp["classifier.weight_quantized"]
    a=to_array(w).copy()
    z=to_array(pp["classifier.weight_zero_point"]).item()
    a.reshape(-1)[list(ids)]=z
    w.CopyFrom(from_array(a,w.name))


def bypass(m,layer,kind):
    """Keep shape and exact skip; leave the transformer inputs and other weights alone."""
    from onnx import helper
    nodes={n.name:n for n in m.graph.node}
    prefix=f"/bert/encoder/layer.{layer}"
    attention=nodes[prefix+"/attention/output/Add"]
    feedforward=nodes[prefix+"/output/Add"]
    final=nodes[prefix+"/output/LayerNorm/Add_1"]
    if kind=="block":
        touched,source=final,attention.input[1]
    elif kind=="attention":
        touched,source=attention,attention.input[1]
    elif kind=="ffn":
        touched,source=feedforward,feedforward.input[1]
    else:
        raise ValueError(kind)
    out=touched.output[0]
    touched.CopyFrom(helper.make_node("Identity",[source],[out],name=touched.name))


def add_traces(m,layers):
    from onnx import helper,TensorProto,numpy_helper
    m.graph.initializer.append(numpy_helper.from_array(np.array(0,np.int64),"ablation_cls_zero"))
    for layer in layers:
        n=f"/bert/encoder/layer.{layer}/output/LayerNorm/Add_1_output_0"
        out=f"ablation_trace_{layer}"
        m.graph.node.append(helper.make_node("Gather",[n,"ablation_cls_zero"],[out],axis=1))
        m.graph.output.append(helper.make_tensor_value_info(out,TensorProto.FLOAT,[None,384]))


def graph_run(m,tkpath,pairs,threads,traces=(),patch=None,token_positions=None,token_donor=None,edge_positions=None,edge_heads=(),edge_bias=-1e4):
    import onnx
    import onnxruntime as ort
    from tokenizers import Tokenizer
    onnx.checker.check_model(m)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=threads
    opt.inter_op_num_threads=1
    runtime=ort.InferenceSession(m.SerializeToString(),sess_options=opt,providers=["CPUExecutionProvider"])
    names=["logits",*[f"ablation_trace_{i}" for i in traces]]
    tk=Tokenizer.from_file(str(tkpath));tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    z=np.empty(len(pairs),np.float32)
    width={p.name:int(p.shape[-1]) for p in runtime.get_outputs() if p.name!="logits"}
    h={i:np.empty((len(pairs),width[f"ablation_trace_{i}"]),np.float32) for i in traces}
    for chunk in batches(pairs):
        for at in range(0,len(chunk),BATCH):
            ix=chunk[at:at+BATCH]
            enc=tk.encode_batch([pairs[j] for j in ix])
            data={k:np.array([getattr(e,v) for e in enc],np.int64)
                  for k,v in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
            if edge_positions is not None:
                idx=np.array([(i,h,0,edge_positions[j]) for i,j in enumerate(ix) if edge_positions[j]>=0 for h in edge_heads],
                             dtype=np.int64).reshape(-1,4)
                data["ablation_edge_indices"]=idx
                data["ablation_edge_logits"]=(np.array([edge_bias[int(h)] for h in idx[:,1]],np.float32)
                    if isinstance(edge_bias,dict) else np.full(len(idx),edge_bias,np.float32))
            if token_positions is not None:
                data["ablation_token_indices"]=np.column_stack([np.arange(len(ix)),token_positions[ix]]).astype(np.int64)
            if token_donor is not None:
                data["ablation_token_donor"]=token_donor[ix]
            if patch is not None:
                data["ablation_patch"]=patch[ix,None,:]
            out=runtime.run(names,{p.name:data[p.name] for p in runtime.get_inputs()})
            z[ix]=out[0].reshape(-1)
            for i,a in zip(traces,out[1:]):
                h[i][ix]=a
    return z,h


def exact_affine(pairs,H,w,b,scale):
    """Original integer matmul emulated per batch; retain original weight scale."""
    z=np.empty(len(H),np.float32)
    wi=np.rint(w/scale).astype(np.int32)
    for chunk in batches(pairs):
        for at in range(0,len(chunk),BATCH):
            ix=chunk[at:at+BATCH]
            a=H[ix]; amin=min(0.,float(a.min()));amax=max(0.,float(a.max()))
            s=np.float32((amax-amin)/255 if amax>amin else 1.)
            zp=int(np.clip(np.rint(-amin/s),0,255))
            q=np.clip(np.rint(a/s+zp),0,255).astype(np.int32)-zp
            z[ix]=(q@wi).astype(np.float32)*(s*scale)+b
    return z


def contrasts(H,y,qi):
    pairs=[]
    for i in np.unique(qi):
        a,b=(qi==i)&(y>=2),(qi==i)&(y==1)
        if a.any() and b.any():
            pairs.append(H[a].mean(0)-H[b].mean(0))
    return np.array(pairs)


def mask_sets(H,y,q,w,size):
    c=contrasts(H,y,q).mean(0)
    order=lambda v:np.argsort(-np.abs(v),kind="stable")[:size]
    masks={"contrast_contribution":order(c*w),"mean_activation":order(np.abs(H).mean(0)),
           "static_weight":order(w)}
    rr=np.random.default_rng(9182)
    rank=np.argsort(np.abs(w),kind="stable")
    wanted=set(masks["contrast_contribution"])
    for seed in range(5):
        choices=[]
        for group in np.array_split(rank,4):
            n=len(set(group)&wanted)
            rest=np.array([i for i in group if i not in wanted])
            if len(rest)<n:
                rest=group
            choices.extend(rr.choice(rest,n,replace=False))
        masks[f"weight_band_control_{seed}"]=np.asarray(choices,np.int64)
    return masks,c


def pair_list(B,docs):
    i,j=np.nonzero(B["labels"]>=0)
    return [(B["titles"][a],docs[B["idx"][a,b]]) for a,b in zip(i,j)],i


def prepare(P,docs,model,tk,threads,cache,keys):
    for k in keys:
        B=P[k]
        B["pairs"],B["q"]=pair_list(B,docs)
        B["ce"],B["H"]=cached_run(B["pairs"],model,tk,threads,cache)
        print("cached",k,len(B["pairs"]),flush=True)


def classifier(o,P,docs,model,tk):
    import onnx
    from onnx.numpy_helper import to_array
    prepare(P,docs,model,tk,o.threads,o.cache,("fit","val","test"))
    F,V,T=[P[k] for k in ("fit","val","test")]
    Y,U=V["labels"],T["labels"]
    m=onnx.load(str(model))
    w,b=weights(m)
    step=next(float(to_array(a).item()) for a in m.graph.initializer if a.name=="classifier.weight_scale")
    ve,te=[unpack(B["ce"],B["labels"]) for B in (V,T)]
    threshold=cutoff(ve,Y)
    base=query_metrics(te,U); out={}
    old=exact_affine(T["pairs"],T["H"],w,b,step)
    valid=U[U>=0]
    out["unmasked_simulator_max_error"]=float(np.max(abs(old-T["ce"])))
    if out["unmasked_simulator_max_error"]>.06:
        raise ValueError("Unsupported classifier quantization replay")
    out["frozen"]={"test_gate":gate(te,U,threshold),"ranking":record(base,base)}
    selected,c=mask_sets(F["H"],F["labels"][F["labels"]>=0],F["q"],w,o.mask_channels)
    test_contrast=contrasts(T["H"],valid,T["q"])
    methods={}
    synth,_=fixture()
    # Hold this authored synthetic subset out from unit selection.
    synth=synth[:24]
    reference,_=graph_run(m,tk,synth,o.threads)
    for k,ids in selected.items():
        wm=w.copy();wm[ids]=0.
        v,t=[unpack(exact_affine(B["pairs"],B["H"],wm,b,step),B["labels"]) for B in (V,T)]
        cv=cutoff(v,Y)
        ans={"indices":[int(i) for i in ids],"mean_abs_weight":float(np.abs(w[ids]).mean()),
             "fit_signed_contrast":float((c[ids]*w[ids]).sum()),
             "test_signed_contrast":float((test_contrast[:,ids]@w[ids]).mean()),
             "test_gate":gate(t,U,cv),"test_fixed_cutoff":gate(t,U,threshold),
             "test_gate_paired":gate_paired(t,te,U,cv,threshold),
             "ranking":record(query_metrics(t,U),base)}
        if k in ("contrast_contribution","mean_activation","static_weight","weight_band_control_0"):
            changed=onnx.load(str(model));set_head_mask(changed,ids)
            actual,_=graph_run(changed,tk,synth,o.threads)
            _,synthetic_h=cached_run(synth,model,tk,o.threads)
            approx=exact_affine(synth,synthetic_h,wm,b,step)
            ans["physical_replay_max_abs"]=float(np.max(abs(actual-approx)))
            if ans["physical_replay_max_abs"]>.06:
                raise AssertionError(k)
            ans["synthetic_correct_minus_variant_mean"]=float(np.mean(actual[0::3]-actual[1::3]))
        methods[k]=ans
    out["masked"]=methods
    trace_selected=selected["contrast_contribution"][:8]
    _,context=cached_run(synth[:6],model,tk,o.threads)
    out["authored_examples"]=[{"query":q,"title":title,
                              "pooler_channels":{str(k):float(row[k]) for k in trace_selected},
                              "score":float(z)} for (q,title),row,z in zip(synth[:6],context,reference[:6])]
    return out


def structure(o,P,docs,model,tk):
    import onnx
    selections={}
    for k in ("val","test"):
        B=P[k]; n=min(len(B["titles"]),o.structure_queries)
        selections[k]={a:b[:n] for a,b in B.items()}
    prep=[pair_list(B,docs)[0] for B in selections.values()]
    out={}
    base=None
    Y,U=[B["labels"] for B in selections.values()]
    synth,_=fixture()
    synth=synth[:48]
    original=onnx.load(str(model));add_traces(original,(0,2,5))
    zz,h=graph_run(original,tk,synth,o.threads,(0,2,5))
    out["synthetic_cls_l2_correct_vs_wrong"]={str(i):float(np.linalg.norm(H[0::3]-H[1::3],axis=1).mean()) for i,H in h.items()}
    for layer,kind in ((-1,"intact"),(0,"block"),(2,"block"),(5,"block"),(5,"attention"),(5,"ffn")):
        m=onnx.load(str(model))
        if layer>=0:
            bypass(m,layer,kind)
        sc=[graph_run(m,tk,x,o.threads)[0] for x in prep]
        v,t=[unpack(x,L) for x,L in zip(sc,(Y,U))]
        cv=cutoff(v,Y)
        if base is None:
            base,base_cv=t,cv
        z=graph_run(m,tk,synth,o.threads)[0]
        if layer==-1 and np.max(abs(z-zz))>1e-5:
            raise AssertionError("Tracing altered original logits")
        out[f"{kind}:{layer}"]={"gate":gate(t,U,cv),"gate_paired":gate_paired(t,base,U,cv,base_cv),
            "ranking":record(query_metrics(t,U),query_metrics(base,U)),
            "synthetic_correct_above_variant":float(np.mean(z[0::3]>z[1::3])),
            "synthetic_correct_margin":float(np.mean(z[0::3]-z[1::3]))}
        print(kind,layer,flush=True)
    return out


def main(o):
    P,docs,_=sample(o.cache,320,150,400,test_offset=o.offset)
    model,tk=assets(o.cache)
    method=classifier if o.mode=="classifier" else structure
    r=method(o,P,docs,model,tk)
    r["protocol"]={"mode":o.mode,"offset":o.offset,"structure_queries":o.structure_queries,
                   "mask_channels":o.mask_channels,"model_sha256":hashlib.sha256(model.read_bytes()).hexdigest()}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    tmp=o.out.with_suffix(".partial.json");tmp.write_text(json.dumps(r,separators=(",",":"),sort_keys=True)+"\n");tmp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("classifier","structure"),default="classifier")
    p.add_argument("--offset",type=int,default=250)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--mask-channels",type=int,default=24)
    p.add_argument("--structure-queries",type=int,default=64)
    main(p.parse_args())
