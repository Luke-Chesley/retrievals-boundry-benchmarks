"""Mask equal-size attention-head and FFN groups by zeroing projection rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from run import contrasts, graph_run, pair_list
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets
from verifier_challenge import fixture


def parameter(m,layer,kind):
    prefix=f"/bert/encoder/layer.{layer}"
    target=prefix+("/attention/output/dense/MatMul_quant" if kind=="head" else "/output/dense/MatMul_quant")
    mm=next(n for n in m.graph.node if n.name==target)
    if mm.op_type!="MatMulInteger":
        raise ValueError(target)
    bank={a.name:a for a in m.graph.initializer}
    wa,za=bank[mm.input[1]],bank[mm.input[3]]
    from onnx.numpy_helper import to_array
    a=to_array(wa)
    z=to_array(za)
    if (a.shape[1]!=384 or not z.size in (1,a.shape[1]) or
        a.shape[0]!=(384 if kind=="head" else 1536)):
        raise ValueError("Unexpected projection dimensions")
    trace=("/attention/self/Reshape_3_output_0" if kind=="head" else
           "/intermediate/intermediate_act_fn/Mul_1_output_0")
    return wa,a,z,prefix+trace


def mask_projection(m,layer,kind,rows):
    from onnx.numpy_helper import from_array
    wa,a,z,_=parameter(m,layer,kind)
    x=a.copy()
    x[rows]=z
    selected=int(np.count_nonzero(x!=a))
    wa.CopyFrom(from_array(x,wa.name))
    return selected


def traced_context(m,layer,kind):
    from onnx import helper,TensorProto,numpy_helper
    _,a,_,trace=parameter(m,layer,kind)
    shape=int(a.shape[0])
    name=f"ablation_trace_{kind}{layer}"
    index=f"ablation_cls_{kind}{layer}"
    m.graph.initializer.append(numpy_helper.from_array(np.array(0,np.int64),index))
    m.graph.node.append(helper.make_node("Gather",[trace,index],[name],axis=1))
    m.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[None,shape]))


def groups(m,layer,kind,D,H,heads=12):
    _,a,z,_=parameter(m,layer,kind)
    w=a.astype(np.float32)-z.astype(np.float32)
    contrast=D.mean(0)
    activation=np.abs(H).mean(0)
    if kind=="head":
        units=np.arange(w.shape[0]).reshape(heads,-1)
        signal=np.linalg.norm(np.einsum("ij,ijk->ik",contrast[units],w[units]),axis=1)
        static=np.linalg.norm(w[units],axis=(1,2))
        mag=activation[units].mean(1)
        k=2
    else:
        units=np.arange(w.shape[0])[:,None]
        static=np.linalg.norm(w,axis=1)
        signal=np.abs(contrast)*static
        mag=activation
        k=64
    def top(x):return np.argsort(-x,kind="stable")[:k]
    choice={"contrast":top(signal),"activation_only":top(mag),"static":top(static)}
    r=np.random.default_rng(1019+layer)
    selected=set(choice["contrast"])
    pools=np.argsort(static,kind="stable")
    for seed in (0,1):
        picks=[]
        for block in np.array_split(pools, 3 if kind=="head" else 6):
            count=len(set(block)&selected)
            rest=[j for j in block if j not in selected]
            picks.extend(r.choice(rest if len(rest)>=count else block,count,replace=False))
        choice[f"norm_band_{seed}"]=np.array(picks,np.int64)
    return {k:(v,units[v].reshape(-1)) for k,v in choice.items()}


def run(o):
    import onnx
    P,docs,_=sample(o.cache,320,150,400,test_offset=o.offset)
    # All fit examples are chosen by the deterministic query order, no sorting by labels or model output.
    part={k:{n:v[:(o.fit_queries or o.queries) if k=="fit" else o.queries] for n,v in P[k].items()} for k in P}
    fit,val,test=[part[k] for k in ("fit","val","test")]
    model,tk=assets(o.cache)
    m=onnx.load(str(model))
    for kind in ("head","ffn"):
        traced_context(m,o.layer,kind)
    f_pairs,f_q=pair_list(fit,docs)
    _,H=graph_run(m,tk,f_pairs,o.threads,[f"head{o.layer}",f"ffn{o.layer}"])
    V,_=pair_list(val,docs)
    T,_=pair_list(test,docs)
    yv,yt=val["labels"],test["labels"]
    yf=fit["labels"][fit["labels"]>=0]
    synth,_=fixture()
    synth=synth[:48]
    original=onnx.load(str(model))
    vv,vt,sz=[graph_run(original,tk,p,o.threads)[0] for p in (V,T,synth)]
    vv,vt=unpack(vv,yv),unpack(vt,yt)
    cv0=cutoff(vv,yv)
    base=query_metrics(vt,yt)
    out={"baseline":{"gate":gate(vt,yt,cv0),"ranking":record(base,base),
                     "synthetic_margin":float(np.mean(sz[0::3]-sz[1::3]))},"groups":{},
         "layer":o.layer,"offset":o.offset,"query_counts":{k:len(v["titles"]) for k,v in part.items()},
         "contrast_fit_queries":sum(1 for i in np.unique(f_q) if
                         np.any((f_q==i)&(yf>=2)) and np.any((f_q==i)&(yf==1)))}
    for kind in ("head","ffn"):
        h=H[f"{kind}{o.layer}"]
        c=contrasts(h,yf,f_q)
        options=groups(original,o.layer,kind,c,h)
        if o.compact:
            options={k:v for k,v in options.items() if k in ("contrast","static","norm_band_0")}
        report={}
        seen={}
        for name,(units,indices) in options.items():
            idx=tuple(sorted(indices.tolist()))
            if idx in seen:
                report[name]={**seen[idx],"duplicate_mask":True}
                continue
            edited=onnx.load(str(model))
            changed=mask_projection(edited,o.layer,kind,indices)
            zv,zt,zz=[graph_run(edited,tk,p,o.threads)[0] for p in (V,T,synth)]
            av,at=unpack(zv,yv),unpack(zt,yt)
            c=cutoff(av,yv)
            info={"units":units.tolist(),"masked_projection_rows":len(idx),
                  "changed_integer_parameters":changed,"gate":gate(at,yt,c),
                  "paired_gate":gate_paired(at,vt,yt,c,cv0),
                  "ranking":record(query_metrics(at,yt),base),
                  "synthetic_margin":float(np.mean(zz[0::3]-zz[1::3])),
                  "synthetic_accuracy":float(np.mean(zz[0::3]>zz[1::3]))}
            report[name]=info
            seen[idx]=info
            print(kind,name,flush=True)
        out["groups"][kind]=report
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--layer",type=int,default=5)
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--queries",type=int,default=32)
    p.add_argument("--fit-queries",type=int)
    p.add_argument("--compact",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
