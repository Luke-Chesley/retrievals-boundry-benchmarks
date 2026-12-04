"""Try recovering a shortened E5 query encoder against the intact document index."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from encoder_layers import bypass, vectors
from dense_geometry import unit
from semantic_relevance import normalized_query, record, sample
from wands_transfer import data, held_out, wands_embeddings
from wands_boundary import metrics


def fit(X,Y,kind,reg=.1):
    mx,my=X.mean(0),Y.mean(0)
    x,y=X-mx,Y-my
    cov=(x.T@x)/len(x)
    cross=(x.T@y)/len(x)
    if kind=="procrustes":
        a,_,b=np.linalg.svd(cross,full_matrices=False)
        w=a@b
    elif kind=="ridge":
        w=np.linalg.solve(cov+reg*np.trace(cov)/len(cov)*np.eye(cov.shape[0]),cross)
    else:
        raise ValueError(kind)
    return lambda z:unit((z-mx)@w+my)


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,rels,_,_=data(o.cache)
    q0,d0=wands_embeddings(o.cache,Q,D,o.threads)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
    ckpt=folder/"model.onnx"
    tk=Tokenizer.from_file(str(folder/"tokenizer.json"))
    tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    net=onnx.load(str(ckpt));bypass(net,11,"block")
    graph=net.SerializeToString()
    pure=vectors(graph,Q,tk,cfg,o.threads)
    domain_fit=[];valid=[];test=[]
    for i,q in enumerate(Q):
        if held_out(q):
            test.append(i)
        elif hashlib.sha256(("wands-align:"+normalized_query(q)).encode()).digest()[0]<153:
            domain_fit.append(i)
        else:
            valid.append(i)
    held={normalized_query(Q[i]) for i in [*valid,*test]}
    P,_,_=sample(o.cache,o.distill_queries,32,12)
    external=[q for q in P["fit"]["titles"] if normalized_query(q) not in held]
    short=vectors(graph,external,tk,cfg,o.threads)
    teacher=vectors(str(ckpt),external,tk,cfg,o.threads)
    V=np.array([*valid,*test])
    metrics_names=("exact_recall500","partial_recall500","judgment_coverage","irrelevant_count","unjudged_count")
    def evaluate(q):
        r=np.argsort(-(q@d0.T),axis=1,kind="stable")[:,:500]
        return np.asarray([metrics(row,rels[i]) for i,row in zip(V,r)])
    ref=evaluate(q0[V])
    out={"shortened_unaligned":evaluate(pure[V]),"intact":ref}
    tables={"external_esci":(short,teacher),"wands_no_labels":(pure[domain_fit],q0[domain_fit]),
            "combined":(np.concatenate([short,pure[domain_fit]]),np.concatenate([teacher,q0[domain_fit]]))}
    for k,(x,y) in tables.items():
        for kind,reg in (("procrustes",.1),("ridge",.1),("ridge",1.)):
            name=f"{k}:{kind}:{reg:g}"
            out[name]=evaluate(fit(x,y,kind,reg)(pure[V]))
            print(name,flush=True)
    n=len(valid)
    args=dict(validation=slice(None,n),test=slice(n,None))
    report={}
    constraints=[]
    for k,x in out.items():
        report[k]={group:record(dict(zip(metrics_names,x[use].T)),dict(zip(metrics_names,ref[use].T)))
                   for group,use in args.items()}
        if k!="intact" and x[:n,1].mean()>=ref[:n,1].mean()-.01:
            constraints.append(k)
    winner=max(constraints,key=lambda k:out[k][:n,0].mean()) if constraints else None
    result={"queries":{"external_fit":len(external),"in_domain_fit":len(domain_fit),
                       "validation":len(valid),"test":len(test)},"selected_shortened":winner,
            "partial_loss_guard_points":1.,"variants":report}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/e5-early-exit-alignment.json"))
    p.add_argument("--distill-queries",type=int,default=900)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
