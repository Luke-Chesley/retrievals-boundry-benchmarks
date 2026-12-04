"""Repair one acceptable-vs-complement inversion with one classifier byte."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"activation_ablation"))
import importlib.util
loader=importlib.util.spec_from_file_location("activation_runner",Path(__file__).resolve().parents[1]/"activation_ablation"/"run.py")
ar=importlib.util.module_from_spec(loader);loader.loader.exec_module(ar)
exact_affine,pair_list,weights,graph_run=(ar.exact_affine,ar.pair_list,ar.weights,ar.graph_run)
from semantic_relevance import query_metrics, sample
from semantic_verifier import unpack
from verifier_cache import assets, run as cached_run


def variants(z,h,step,y,q,cap):
    cases=[]
    for i in np.unique(q):
        p=np.flatnonzero((q==i)&(y>=2));c=np.flatnonzero((q==i)&(y==1))
        for a in p:
            for b in c:
                gap=z[b]-z[a]
                if .03<=gap<=.8:
                    cases.append((gap,i,a,b))
    # Exclude near ties: practical target must clear the original inversion.
    if not cases:
        raise ValueError("No qualifying pair inversion")
    gap,i,a,b=min(cases)
    delta=h[a]-h[b]
    n=np.ceil((gap+.003)/(np.maximum(abs(delta),1e-10)*step)).astype(np.int64)
    return (i,a,b,float(gap)),[(int(j),int(s*np.sign(delta[j]))) for j,s in enumerate(n) if 1<=s<=cap]


def out_table(base,edited,y):
    valid=y>=0
    a=np.argsort(-np.where(valid,base,-np.inf),axis=1,kind="stable")[:,:10]
    b=np.argsort(-np.where(valid,edited,-np.inf),axis=1,kind="stable")[:,:10]
    changed=np.abs(base[valid]-edited[valid])
    return {"queries":len(a),"pairs":int(np.sum(valid)),"scores_changed_over_1e-7":int((changed>1e-7).sum()),
            "average_abs_score_change":float(changed.mean()),
            "top10_order_changed":int(np.sum(np.any(a!=b,axis=1))),
            "top10_set_changed":int(sum(set(x)!=set(z) for x,z in zip(a,b))),
            "ndcg10_delta":float((query_metrics(edited,y)["ndcg10"]-query_metrics(base,y)["ndcg10"]).mean())}


def run(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    path,tok=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=o.offset)
    src=onnx.load(str(path))
    w,b=weights(src)
    actual={}
    for p in src.graph.initializer:
        if p.name.startswith("classifier.weight"):
            actual[p.name]=to_array(p)
    step=float(actual["classifier.weight_scale"].item())
    old=actual["classifier.weight_quantized"].reshape(-1).astype(int)
    cached={}
    for key in ("fit","val","test"):
        B=P[key]
        pp,ix=pair_list(B,D)
        z,h=cached_run(pp,path,tok,o.threads,o.cache)
        cached[key]=(pp,ix,z,h,B["labels"])
    pp,ix,z,h,f=cached["fit"]
    y=f[f>=0]
    (anchor,a,bad,gap),cands=variants(z,h,step,y,ix,o.cap)
    result={"original_complement_minus_acceptable":gap,"queries":{k:len(x[-1]) for k,x in cached.items()},
            "one_byte_candidates":len(cands),"variants":{}}
    # Target uses a fit query; the 150 validation queries are locality guards.
    V=cached["val"];T=cached["test"]
    defended=[]
    for j,n in cands:
        if not 0<=old[j]+n<=255:
            continue
        new_w=w.copy();new_w[j]+=n*step
        fit=exact_affine(pp,h,new_w,b,step)
        if fit[a]<=fit[bad]:
            continue
        val=exact_affine(V[0],V[3],new_w,b,step)
        L=out_table(unpack(V[2],V[4]),unpack(val,V[4]),V[4])
        defended.append((L["top10_set_changed"],L["top10_order_changed"],abs(n),j,n))
    result["candidate_fixes"]=len(defended)
    if defended:
        winners={"least_change_in_integer_weight":min(defended,key=lambda x:x[2]),
                 "guard_selected":min(defended)}
        for name,(_,_,_,j,n) in winners.items():
            m=onnx.load(str(path));p=next(a for a in m.graph.initializer if a.name=="classifier.weight_quantized")
            matrix=to_array(p).copy()
            matrix.reshape(-1)[j]=old[j]+n
            p.CopyFrom(from_array(matrix,p.name))
            real_fit=graph_run(m,tok,pp,o.threads)[0]
            real_test=graph_run(m,tok,T[0],o.threads)[0]
            new_w=w.copy();new_w[j]+=n*step
            expected=exact_affine(T[0],T[3],new_w,b,step)
            diff=float(np.max(abs(real_test-expected)))
            if diff>.06:
                raise AssertionError(f"Unsupported integer replay: {diff}")
            result["variants"][name]={"coordinate":j,"integer_steps":n,"float_weight_delta":n*step,
               "same_query_acceptable_minus_complement":float(real_fit[a]-real_fit[bad]),
               "target_fixed":bool(real_fit[a]>real_fit[bad]),"other_test_queries":out_table(
                   unpack(T[2],T[4]),unpack(real_test,T[4]),T[4]),"physical_vs_exact_replay_max_abs":diff}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/cross-encoder.json"))
    p.add_argument("--offset",type=int,default=650)
    p.add_argument("--cap",type=int,default=32)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
