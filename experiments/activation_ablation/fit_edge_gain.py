"""Fit two causal edge gains with same-query pairwise loss, then replay real ONNX."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from tokenizers import Tokenizer

from edge_gain import bias_graph, number_pos
from run import graph_run, pair_list
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from semantic_verifier import cutoff, unpack
from verifier_cache import assets, TOKENS


def run(o):
    import onnx
    source,tkpath=assets(o.cache)
    G=onnx.load(str(source));bias_graph(G)
    tok=Tokenizer.from_file(str(tkpath));tok.enable_truncation(max_length=TOKENS,strategy="longest_first")
    P,docs,_=sample(o.cache,320,150,o.test_n,test_offset=o.offset)
    spec=json.loads(o.recipe.read_text())["groups"]["head"]
    ids=spec["contrast"]["units"] if o.group=="contrast" else spec["norm_band_0"]["units"]
    if len(set(ids))!=2:
        raise ValueError("Requires two distinct observed heads")
    B={}
    def evaluate(k,v):
        y,p,pos,g=B[k]
        return graph_run(G,tkpath,p,o.threads,edge_positions=pos,edge_heads=ids,
                         edge_bias={i:float(a) for i,a in zip(ids,v)})[0]
    for key,b in P.items():
        sel=np.array([len(re.findall(r"\b[0-9]+\b",q))==1 for q in b["titles"]])
        d={k:(v[sel] if hasattr(v,"shape") else [a for a,i in zip(v,sel) if i]) for k,v in b.items()}
        p,g=pair_list(d,docs)
        B[key]=(d["labels"],p,number_pos(tok,p),g)
    refs={k:evaluate(k,[0.]*len(ids)) for k in B}
    y,g=B["fit"][0],B["fit"][3]
    flat=y[y>=0]
    step=.2
    cols=[]
    for j in range(len(ids)):
        direction=np.eye(len(ids))[j]*step
        cols.append((evaluate("fit",direction)-evaluate("fit",-direction))/(2*step))
    X=np.stack(cols,axis=1)
    f=[];s=[];W=[]
    rng=np.random.default_rng(693)
    comps=((3,1,2.),(2,1,2.),(3,0,1.),(2,0,1.),(3,2,.25))
    for i in np.unique(g):
        pool=np.flatnonzero(g==i)
        local=[]
        for hi,lo,weight in comps:
            pairs=np.array([(a,b) for a in pool[flat[pool]==hi] for b in pool[flat[pool]==lo]])
            if not len(pairs):
                continue
            if len(pairs)>36:
                pairs=pairs[rng.choice(len(pairs),36,replace=False)]
            local.extend((a,b,weight/len(pairs)) for a,b in pairs)
        if local:
            A,D,m=map(np.asarray,zip(*local));A=A.astype(int);D=D.astype(int)
            f.extend(X[A]-X[D])
            s.extend(refs["fit"][A]-refs["fit"][D])
            W.extend(m/m.sum())
    F,S,W=map(np.asarray,(f,s,W));W/=W.sum()
    variants={"frozen":np.zeros(len(ids))}
    for penalty in (.01,.05,.2):
        def objective(w):
            z=S+F@w
            return float(W@np.logaddexp(0,-z)+.5*penalty*(w@w)), -(F.T@(W*expit(-z)))+penalty*w
        opt=minimize(objective,np.zeros(len(ids)),jac=True,method="L-BFGS-B",bounds=[(-1.5,1.5)]*len(ids))
        if not opt.success:
            raise RuntimeError(opt.message)
        variants[f"pair_l2:{penalty:g}"]=opt.x
    Y,T=B["val"][0],B["test"][0]
    v0,t0=unpack(refs["val"],Y),unpack(refs["test"],T)
    floor=cutoff(v0,Y)
    v_gate=gate(v0,Y,floor)
    rank_guard=query_metrics(v0,Y)["ndcg10"].mean()
    out={}
    for name,w in variants.items():
        z1,z2=([refs[k] for k in ("val","test")] if name=="frozen" else
               [evaluate(k,w) for k in ("val","test")])
        a,b=unpack(z1,Y),unpack(z2,T)
        cut=cutoff(a,Y);g0=gate(a,Y,cut);nd=float(query_metrics(a,Y)["ndcg10"].mean())
        physical=evaluate("fit",w)
        out[name]={"weights":w.tolist(),"fit_surrogate_score_mae":float(np.abs(physical-(refs["fit"]+X@w)).mean()),
                   "val":g0,"threshold":cut,"val_ndcg10":nd,"test":gate(b,T,cut),
                   "test_paired":gate_paired(b,t0,T,cut,floor),"test_ranking":record(query_metrics(b,T),query_metrics(t0,T)),
                   "eligible":g0["irrelevant_pass"]<=v_gate["irrelevant_pass"]+.0025 and nd>=rank_guard-.0025}
        print(name,w,flush=True)
    valid=[k for k,v in out.items() if v["eligible"]]
    best=min(valid,key=lambda k:(out[k]["val"]["complement_pass"],out[k]["val"]["irrelevant_pass"],k!="frozen"))
    result={"heads":ids,"group":o.group,"queries":{k:len(v[0]) for k,v in B.items()},
            "fit_pairs":len(F),"selected":best,"variants":out,"test_offset":o.offset}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True,default=lambda a:a.item())+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--recipe",type=Path,default=Path("experiments/activation_ablation/subspace.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/activation_ablation/fit-edge-gain.json"))
    p.add_argument("--group",choices=("contrast","norm_band_0"),default="contrast")
    p.add_argument("--offset",type=int,default=5050)
    p.add_argument("--test-n",type=int,default=600)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
