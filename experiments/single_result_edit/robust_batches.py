"""Fit classifier edits across batching contexts and replay on fresh contexts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from cross_encoder_weight import graph_run, out_table, pair_list, variants
from cross_sparse import effective
from semantic_relevance import sample
from semantic_verifier import unpack
from verifier_cache import assets, BATCH, run as cached_run


def design(anchor,source,path,tok,threads,seed,n):
    rng=np.random.default_rng(seed)
    pairs=[list(anchor)]
    for _ in range(n):
        ix=rng.choice(len(source),BATCH-2,replace=False)
        pairs.append([*anchor,*[source[i] for i in ix]])
    scores=[];diff=[]
    for batch in pairs:
        z,h=cached_run(batch,path,tok,threads)
        x=effective(batch,h)
        scores.append(float(z[0]-z[1]))
        diff.append(x[0]-x[1])
    return pairs,np.asarray(scores),np.stack(diff)


def choose(A,b,old,support,max_time=9):
    m=len(support)
    d=A[:,support]
    upper=np.r_[255-old[support],old[support]]
    objective=np.ones(2*m)
    mat=np.concatenate([d,-d],axis=1)
    r=milp(objective,integrality=np.ones(2*m),bounds=Bounds(np.zeros(2*m),upper),
           constraints=LinearConstraint(mat,b,np.full(len(b),np.inf)),
           options={"time_limit":max_time})
    if r.x is None:
        return None,r.message
    w=np.rint(r.x).astype(int)
    v=w[:m]-w[m:]
    if np.min(d@v-b)<-1e-7:
        return None,"integer solution did not meet all fit-context inequalities"
    return v,r.message


def main(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    path,tok=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    m=onnx.load(str(path))
    initial={a.name:to_array(a) for a in m.graph.initializer if a.name.startswith("classifier.weight")}
    older=initial["classifier.weight_quantized"].reshape(-1).astype(np.int64)
    scale=float(initial["classifier.weight_scale"].item())
    f,ix=pair_list(P["fit"],D)
    Y=P["fit"]["labels"];Y=Y[Y>=0]
    z,h=cached_run(f,path,tok,o.threads,o.cache)
    (_,a,b,gap),_=variants(z,h,scale,Y,ix,255)
    V,_=pair_list(P["val"],D);T,_=pair_list(P["test"],D)
    anchor=(f[a],f[b])
    fit,fit_margin,X=design(anchor,V,path,tok,o.threads,887,8)
    test,test_margin,Y=design(anchor,T,path,tok,o.threads,1937,12)
    X=X*scale
    Y=Y*scale
    required=.008-fit_margin
    # Rank a coordinate by worst signed response across fit contexts.
    positive=(255-older)*np.min(X,axis=0)
    negative=-older*np.max(X,axis=0)
    mean_border=np.abs(np.mean(X,axis=0))
    priority=np.argsort(-(np.maximum(positive,negative)+100*mean_border),kind="stable")
    output={"original_target_gap":gap,"fit_baseline_margin":fit_margin.tolist(),
             "test_baseline_margin":test_margin.tolist(),"methods":{}}
    best=None
    for n in (8,32,64,128,384):
        support=priority[:n]
        w,state=choose(X,required,older,support)
        if w is None:
            output["methods"][str(n)]={"solver_status":state,"feasible_on_fit":False}
        else:
            output["methods"][str(n)]={"solver_status":state,"feasible_on_fit":True,
                "nz_weights":int(np.count_nonzero(w)),
                "test_predicted_margins":(test_margin+Y[:,support]@w).tolist()}
            if best is None or np.count_nonzero(w)<best[0]:
                best=(int(np.count_nonzero(w)),support,w.copy())
        print(n,state,flush=True)
    if best is not None:
        n,support,w=best
        m=onnx.load(str(path))
        p=next(a for a in m.graph.initializer if a.name=="classifier.weight_quantized")
        a=to_array(p).copy();a.reshape(-1)[support]=older[support]+w
        p.CopyFrom(from_array(a,p.name))
        observed=[]
        for b in test:
            t=graph_run(m,tok,b,o.threads)[0];observed.append(float(t[0]-t[1]))
        output["physical_selected"]={"weights_changed":n,"test_margin":observed,
                  "tensor":p.name, "channels_and_integer_steps":[[int(j), int(v)] for j,v in zip(support,w) if v],
                  "test_contexts_fixed":int((np.asarray(observed)>0).sum()),
                  "marketplace_scope":"Quantization context test on public judged pairs only."}
        old,_=cached_run(T,path,tok,o.threads,o.cache)
        changed=graph_run(m,tok,T,o.threads)[0]
        L=P["test"]["labels"]
        output["physical_selected"]["other_queries"]=out_table(unpack(old,L),unpack(changed,L),L)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(output,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/robust-batches.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
