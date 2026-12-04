"""Compute minimal support for an actual relevance inversion in each fit query."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_encoder_weight import graph_run, out_table, pair_list, weights
from cross_sparse import effective
from semantic_relevance import sample
from semantic_verifier import unpack
from verifier_cache import assets, run as cached_run


def run(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    source,tok=assets(o.cache)
    M=onnx.load(str(source))
    props={x.name:to_array(x) for x in M.graph.initializer if x.name.startswith("classifier.weight")}
    old=props["classifier.weight_quantized"].reshape(-1).astype(np.int64)
    sc=float(props["classifier.weight_scale"].item())
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    fit=P["fit"];A,idx=pair_list(fit,D)
    score,H=cached_run(A,source,tok,o.threads,o.cache)
    X=effective(A,H)
    Y=fit["labels"];Y=Y[Y>=0]
    cases=[]
    for i in np.unique(idx):
        p=np.flatnonzero((idx==i)&(Y>=2))
        n=np.flatnonzero((idx==i)&(Y==1))
        options=[]
        for a in p:
            for b in n:
                gap=float(score[b]-score[a])
                if .03<=gap<=.3:
                    options.append((gap,int(a),int(b)))
        if not options:continue
        cases.append((min(options),int(i)))
    counts={}; examples=[]
    for (g,a,b),i in cases:
        sens=(X[a]-X[b])*sc
        bound=np.where(sens>=0,255-old,-old)
        cap=sens*bound
        order=np.argsort(-cap,kind="stable")
        need=g+.003
        n=int(np.searchsorted(np.cumsum(cap[order]),need)+1)
        k=n if n<=len(old) else "impossible"
        counts[str(k)]=counts.get(str(k),0)+1
        examples.append((n,g,i,a,b,cap,order,sens,bound))
    result={"one_fit_inversion_per_query":len(cases),"min_changed_bytes_distribution":counts,
            "pressure_window":[.03,.3],"required_margin":.003,"physical_replications":[]}
    if examples:
        test=P["test"]
        pp,ix=pair_list(test,D)
        base,Ht=cached_run(pp,source,tok,o.threads,o.cache)
        L=test["labels"]
        by=sorted(examples,key=lambda x:(x[0],x[1]))
        for row in [by[0],by[len(by)//2]]:
            n,g,_,a,b,cap,order,sens,bound=row
            if n>len(old):continue
            j=order[:n]; dz=bound[j].copy()
            rem=g+.003-float(dz[:-1]@sens[j[:-1]])
            dz[-1]=int(np.ceil(rem/abs(sens[j[-1]]))*np.sign(sens[j[-1]]))
            net=onnx.load(str(source))
            init=next(x for x in net.graph.initializer if x.name=="classifier.weight_quantized")
            data=to_array(init).copy()
            data.reshape(-1)[j]=old[j]+dz
            init.CopyFrom(from_array(data,init.name))
            z=graph_run(net,tok,A,o.threads)[0]
            test_z=graph_run(net,tok,pp,o.threads)[0]
            result["physical_replications"].append({"bytes":int(n),"original_inversion":g,
                       "new_acceptable_minus_complement":float(z[a]-z[b]),
                       "physically_fixed":bool(z[a]>z[b]),"heldout":out_table(unpack(base,L),unpack(test_z,L),L)})
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/cross-census.json"))
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
