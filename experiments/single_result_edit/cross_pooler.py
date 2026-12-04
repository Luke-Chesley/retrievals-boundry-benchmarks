"""Test one upstream MiniLM pooler byte as an alternative to a last-head edit."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_encoder_weight import exact_affine, graph_run, out_table, pair_list, variants, weights
from cross_sparse import effective
from semantic_relevance import sample
from semantic_verifier import unpack
from verifier_cache import assets


def traced(m):
    from onnx import helper,TensorProto
    for tag,node in (
        ("input","/bert/pooler/Gather_output_0"),
        ("pre","/bert/pooler/dense/Gemm_output_0"),
    ):
        name="ablation_trace_"+tag
        m.graph.node.append(helper.make_node("Identity",[node],[name]))
        m.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[None,384]))


def run(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    model,tk=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    source=onnx.load(str(model)); trace=onnx.load(str(model));traced(trace)
    w,b=weights(source)
    pp={x.name:to_array(x) for x in source.graph.initializer}
    step=float(pp["classifier.weight_scale"].item())
    W=pp["bert.pooler.dense.weight_quantized"]
    ps0=pp["bert.pooler.dense.weight_scale"]
    scale=np.full(W.shape[1],float(ps0.item())) if ps0.size==1 else ps0.astype(float)
    bounds=np.iinfo(W.dtype);old=W.astype(int)
    C={}
    for k,B in P.items():
        pairs,idx=pair_list(B,D)
        z,h=graph_run(trace,tk,pairs,o.threads,("input","pre"))
        C[k]=(pairs,idx,z,effective(pairs,h["input"]),h["pre"],B["labels"])
        print(k,len(pairs),flush=True)
    pair,i,z,x,R,y=C["fit"]
    h=np.tanh(R)
    (q,a,c,gap),_=variants(z,h,step,y[y>=0],i,255)
    dz=h[a]-h[c]
    def predict(B,j,k,steps):
        pairs,_,_,Q,F,_=B
        g=np.tanh(F)
        g[:,k]=np.tanh(F[:,k]+Q[:,j]*(steps*scale[k]))
        return exact_affine(pairs,g,w,b,step)
    sens=(np.outer(x[a],w*(1.-h[a]**2))-np.outer(x[c],w*(1.-h[c]**2)))*scale
    wanted=gap+.003
    approx=np.divide(wanted,sens,out=np.full_like(sens,np.inf),where=abs(sens)>1e-10)
    room=np.where(sens>=0,bounds.max-old,old-bounds.min)
    valid=np.isfinite(approx)&(abs(approx)<=room)
    order=np.argsort(np.where(valid,abs(approx),np.inf).ravel())[:o.candidates]
    order=order[np.isfinite(np.where(valid,abs(approx),np.inf).ravel()[order])]
    repairs=[]
    V=C["val"];T=C["test"]
    for j,k in (np.unravel_index(v,W.shape) for v in order):
        first=max(1,int(np.ceil(abs(approx[j,k]))))
        bound=int(room[j,k])
        sign=int(np.sign(sens[j,k]))
        for step_count in list(dict.fromkeys([first,min(first+2,bound),min(first+6,bound),min(first*2,bound),bound])):
            nz=int(step_count*sign)
            ref=predict(C["fit"],j,k,nz)
            if ref[a]<=ref[c]:
                continue
            val=predict(V,j,k,nz)
            stats=out_table(unpack(V[2],V[-1]),unpack(val,V[-1]),V[-1])
            repairs.append((stats["top10_set_changed"],stats["top10_order_changed"],step_count,j,k,nz))
            break
    out={"target_original_inversion":gap,"tested_pooler_byte_coordinates":int(len(order)),
         "guard_feasible_coordinates":len(repairs),"variants":{}}
    if repairs:
        for name,(_,_,_,j,k,s) in (("least_steps",min(repairs,key=lambda z:z[2])),
                                     ("guard_selected",min(repairs))):
            m=onnx.load(str(model))
            init=next(p for p in m.graph.initializer if p.name=="bert.pooler.dense.weight_quantized")
            a0=to_array(init).copy()
            a0[j,k]=old[j,k]+s
            init.CopyFrom(from_array(a0,init.name))
            fit=graph_run(m,tk,pair,o.threads)[0]
            test=graph_run(m,tk,T[0],o.threads)[0]
            err=float(np.max(abs(test-predict(T,j,k,s))))
            if err>.06:
                raise ValueError(f"Unexpected physical-vs-analytic replay {err}")
            out["variants"][name]={"input_channel":int(j),"output_channel":int(k),"stored_byte_steps":int(s),
                "new_target_correct_minus_wrong":float(fit[a]-fit[c]),"fixed":bool(fit[a]>fit[c]),
                "other_queries":out_table(unpack(T[2],T[-1]),unpack(test,T[-1]),T[-1]),"max_score_replay_error":err}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    t=o.out.with_suffix(".partial.json");t.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");t.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/cross-pooler.json"))
    p.add_argument("--candidates",type=int,default=40)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
