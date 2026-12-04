"""Check large one-byte pooler edits missed by the linear screen."""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_pooler import traced
from cross_sparse import effective
from cross_encoder_weight import graph_run, out_table, pair_list, variants, weights
from semantic_relevance import sample
from semantic_verifier import unpack
from verifier_cache import assets, batches, BATCH, run as cached_run


def forward(x,w,b,scale):
    lo=min(0.,float(x.min()));hi=max(0.,float(x.max()))
    s=np.float32((hi-lo)/255 if hi>lo else 1.)
    zp=int(np.clip(np.rint(-lo/s),0,255))
    q=np.clip(np.rint(x/s+zp),0,255).astype(np.int32)-zp
    vi=np.rint(w/scale).astype(np.int32)
    return (q@vi).astype(np.float32)*(s*scale)+b


def run(o):
    import onnx
    from onnx.numpy_helper import from_array,to_array
    model,tk=assets(o.cache)
    P,D,_=sample(o.cache,320,150,400,test_offset=650)
    net=onnx.load(str(model));traced(net)
    W={a.name:to_array(a) for a in net.graph.initializer}
    read,bias=weights(net)
    sc=float(W["classifier.weight_scale"].item())
    wt=W["bert.pooler.dense.weight_quantized"]
    p0=W["bert.pooler.dense.weight_scale"]
    scale=p0.item() if p0.size==1 else p0.astype(np.float64).reshape(-1,1)
    fp,q=pair_list(P["fit"],D)
    pred,h=graph_run(net,tk,fp,o.threads,("input","pre"))
    F=h["pre"];x=effective(fp,h["input"])
    y=P["fit"]["labels"];y=y[y>=0]
    (_,a,c,gap),_=variants(pred,np.tanh(F),sc,y,q,255)
    bounds=np.iinfo(wt.dtype)
    grid=np.arange(-255,256)
    weights_delta=scale*grid[None,:]
    ph=np.tanh(F[[a,c]])
    top=[]
    continuous=0.
    for j in range(wt.shape[0]):
        allowable=((wt[j,:,None].astype(int)+grid>=bounds.min) &
                   (wt[j,:,None].astype(int)+grid<=bounds.max))
        effect=(np.tanh(F[a,:,None]+x[a,j]*weights_delta)-
                np.tanh(F[c,:,None]+x[c,j]*weights_delta)-
                (ph[0]-ph[1])[:,None])*read[:,None]
        effect=np.where(allowable,effect,-np.inf)
        ks=np.argmax(effect,axis=1)
        vv=effect[np.arange(len(ks)),ks]
        high=np.argsort(-vv)[:3]
        continuous=max(continuous,float(np.max(vv)))
        top.extend((float(vv[k]),j,int(k),int(grid[ks[k]])) for k in high)
    tested=sorted(top,reverse=True)[:o.candidates]
    pairb={}
    for block in batches(fp):
        for start in range(0,len(block),BATCH):
            ix=np.asarray(block[start:start+BATCH],np.int64)
            for p in (a,c):
                matched=np.flatnonzero(ix==p)
                if len(matched):
                    pairb[p]=(ix,int(matched.item()))
    recorded=[]
    for cv,j,k,delta in tested:
        shifts=float((p0.item() if p0.size==1 else p0[k])*delta)
        logits=[]
        for p in (a,c):
            ix,position=pairb[p]
            f=F[ix]
            z=np.tanh(f)
            z[:,k]=np.tanh(f[:,k]+x[ix,j]*shifts)
            logits.append(forward(z,read,bias,sc)[position])
        recorded.append((float(logits[0]-logits[1]),cv,j,k,delta))
    chosen=max(recorded)
    real=onnx.load(str(model))
    init=next(v for v in real.graph.initializer if v.name=="bert.pooler.dense.weight_quantized")
    old=to_array(init).copy();_,_,j,k,s=chosen
    old[j,k]=int(old[j,k])+s
    init.CopyFrom(from_array(old,init.name))
    fit=graph_run(real,tk,fp,o.threads)[0]
    z={"original_inversion":gap,"best_continuous_correction":continuous,
       "tested_quantized_candidates":len(tested),
       "best_simulated_correct_minus_wrong":chosen[0],"actual_correct_minus_wrong":float(fit[a]-fit[c]),
       "fixed":bool(fit[a]>fit[c]),"weight":[j,k,s]}
    if z["fixed"]:
        p,_=pair_list(P["test"],D);L=P["test"]["labels"]
        old_logit,_=cached_run(p,model,tk,o.threads,o.cache)
        new_logit=graph_run(real,tk,p,o.threads)[0]
        z["other_test_queries"]=out_table(unpack(old_logit,L),unpack(new_logit,L),L)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    w=o.out.with_suffix(".partial.json");w.write_text(json.dumps(z,separators=(",",":"),sort_keys=True)+"\n");w.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/cross-pooler-scan.json"))
    p.add_argument("--candidates",type=int,default=120)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
