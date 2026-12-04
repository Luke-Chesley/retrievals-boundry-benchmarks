"""Train and replay an existing quantized MiniLM classifier on public ESCI labels."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benchmark import encode
from semantic_relevance import gate, gate_paired, query_metrics, record, sample
from verifier_cache import assets, materialize, run, simulated_head


def cutoff(scores,y,exact=.95,substitute=.95):
    """Highest single validation threshold retaining each positive class."""
    return float(min(np.quantile(scores[y==3],1-exact,method="lower"),
                     np.quantile(scores[y==2],1-substitute,method="lower")))


def unpack(flat,labels):
    valid=labels>=0
    result=np.full(labels.shape,-1e10,np.float32)
    result[valid]=flat
    return result


def variants(H,y,query):
    scaler=StandardScaler().fit(H)
    X=scaler.transform(H)
    inv=1/np.bincount(query)[query]
    recipe={}
    for w in (1.,3.,8.):
        weighted=inv*np.where(y==1,w,1.)
        for reg in (.025,.1,.4):
            fit=LogisticRegression(C=reg,max_iter=800)
            fit.fit(X,y>=2,sample_weight=weighted/weighted.mean())
            coef=(fit.coef_[0]/scaler.scale_).astype(np.float32)
            bias=float(fit.intercept_[0]-np.dot(coef,scaler.mean_))
            recipe[f"head-c{w:g}-reg{reg:g}"]=(coef,bias)
    return recipe


def matched_report(pred,labels):
    # Retention curves use test scores only to describe separation, not to fit thresholds.
    result={}
    for retain in (.9,.95,.975):
        result[str(retain)]={k:gate(s,labels,cutoff(s,labels,retain,retain))
                             for k,s in pred.items()}
    return result


def slices(part,docs,scores,cuts):
    lab=part["labels"]
    text=lambda s:set(re.findall(r"\w+",s.casefold()))
    digits=lambda words:{w for w in words if any(c.isdigit() for c in w)}
    accessories={"case","cover","charger","cable","mount","sleeve","refill","adapter","protector"}
    masks={x:np.zeros(lab.shape,bool) for x in ("high_token_overlap_complements",
              "accessory_term_complements","numeric_mismatch_wrong_items")}
    for i,q in enumerate(part["titles"]):
        qt=text(q); qn=digits(qt)
        for j in np.flatnonzero((lab[i]==0)|(lab[i]==1)):
            dt=text(docs[part["idx"][i,j]]); dn=digits(dt)
            if lab[i,j]==1:
                masks["high_token_overlap_complements"][i,j]=len(qt&dt)/max(len(qt),1)>=.8
                masks["accessory_term_complements"][i,j]=bool((dt-qt)&accessories)
            masks["numeric_mismatch_wrong_items"][i,j]=bool(qn and dn and not(qn&dn))
    return {k:{"n":int(mask.sum()),"rates":{m:float((s[mask]>=cuts[m]).mean()) for m,s in scores.items()}}
            for k,mask in masks.items() if mask.any()}


def main(o):
    cfg=json.loads(Path("models.json").read_text())["e5"]
    P,docs,overlap=sample(o.cache,320,150,400,test_offset=250)
    model,tok=assets(o.cache)
    opt=(64,o.threads,64,"esci-verifier")
    if not o.cross_only:
        dv=encode(o.cache,"e5",cfg,docs,False,*opt)
    print("public verifier:",len(docs),"titles",flush=True)
    for name,B in P.items():
        ix=np.nonzero(B["labels"]>=0)
        pairs=[(B["titles"][i],docs[B["idx"][i,j]]) for i,j in zip(*ix)]
        raw,H=run(pairs,model,tok,o.threads,o.cache)
        B.update(pairs=pairs,ce=unpack(raw,B["labels"]),H=H,query=ix[0])
        if not o.cross_only:
            q=encode(o.cache,"e5",cfg,B["titles"],True,*opt)
            B["cosine"]=(q[:,None,:]*dv[B["idx"]]).sum(2)
        print(name,len(pairs),"joint pairs",flush=True)
    fit=P["fit"]; V=P["val"]; T=P["test"]
    lab=V["labels"]; test=T["labels"]
    heads=variants(fit["H"],fit["labels"][fit["labels"]>=0],fit["query"])
    other=("ce",) if o.cross_only else ("cosine","ce")
    validation={k:V[k] for k in other}
    validation.update({k:unpack(simulated_head(V["pairs"],V["H"],w,b),lab) for k,(w,b) in heads.items()})
    if not o.cross_only:
        old=json.loads(Path("results/semantic_relevance/gate-probe.json").read_text())
        winner=old["winner"]; oldrecipe=old["recipes"][winner]
        assert len(oldrecipe["coefficients"])==3
        from semantic_gate_probe import features
        for B in (V,T):
            x=features(B["cosine"],B["titles"],docs,B["idx"],B["labels"])
            B["prior_relative_gate"]=x[:,:,:3]@oldrecipe["coefficients"]+oldrecipe["intercept"]
        other+=("prior_relative_gate",)
        validation["prior_relative_gate"]=V["prior_relative_gate"]
    val={k:gate(s,lab,cutoff(s,lab)) for k,s in validation.items()}
    chosen=min(heads,key=lambda k:(val[k]["complement_pass"],val[k]["irrelevant_pass"]))
    weight,bias=heads[chosen]
    # Distinct protected-ranking diagnostic: interpolate original and trained
    # heads at fixed strengths and choose only under a validation ranking guard.
    import onnx
    params={x.name:onnx.numpy_helper.to_array(x) for x in onnx.load(str(model)).graph.initializer
            if x.name.startswith("classifier.")}
    w0=(params["classifier.weight_quantized"].reshape(-1).astype(np.float32)
        -float(params["classifier.weight_zero_point"][0]))*params["classifier.weight_scale"][0]
    b0=float(params["classifier.bias"][0])
    scale=float((fit["H"]@w0).std()/max((fit["H"]@weight).std(),1e-8))
    safe={}
    safe_val={"ce":dict(gate=val["ce"],ndcg10=float(query_metrics(V["ce"],lab)["ndcg10"].mean()))}
    for a in (.05,.15,.30,.50):
        w=((1-a)*w0+a*scale*weight).astype(np.float32)
        intercept=(1-a)*b0+a*scale*bias
        sc=unpack(simulated_head(V["pairs"],V["H"],w,intercept),lab)
        safe[a]=(w,intercept,sc)
        safe_val[a]=dict(gate=gate(sc,lab,cutoff(sc,lab)),
                         ndcg10=float(query_metrics(sc,lab)["ndcg10"].mean()))
    eligible=[k for k,x in safe_val.items() if x["ndcg10"]>=safe_val["ce"]["ndcg10"]-.005]
    protected=min(eligible,key=lambda k:(safe_val[k]["gate"]["complement_pass"],-safe_val[k]["ndcg10"]))
    teacher=StandardScaler().fit(fit["H"])
    fit_y=fit["labels"][fit["labels"]>=0]
    fit_w=1/np.bincount(fit["query"])[fit["query"]]
    four=LogisticRegression(C=.1,max_iter=800)
    four.fit(teacher.transform(fit["H"]),fit_y,sample_weight=fit_w/fit_w.mean())
    four_score=lambda B:unpack(four.predict_proba(teacher.transform(B["H"]))[:,four.classes_>=2].sum(1),B["labels"])
    for B in (V,T):
        B["four_way_probe"]=four_score(B)
    other+=("four_way_probe",)
    output=o.cache/"esci"/"verifier-head-selected.onnx"
    changed,decoded=materialize(model,output,weight,bias)
    # Calibrate and test the physically edited model, with the same original graph.
    v,_=run(V["pairs"],output,tok,o.threads,o.cache,want_hidden=False)
    t,_=run(T["pairs"],output,tok,o.threads,o.cache,want_hidden=False)
    error={k:float(np.max(np.abs(x-(P[k]["H"]@decoded+bias)))) for k,x in (("val",v),("test",t))}
    for k,e in error.items():
        if e>.25:
            raise ValueError(f"Excess quantization error {k}: {e}")
    max_replay_error={k:float(np.max(np.abs(x-simulated_head(P[k]["pairs"],P[k]["H"],weight,bias))))
                      for k,x in (("val",v),("test",t))}
    pred={k:T[k] for k in other}
    pred["tuned_head"]=unpack(t,test)
    cv={k:cutoff(V[k],lab) for k in other}
    cv["tuned_head"]=cutoff(unpack(v,lab),lab)
    if protected!="ce":
        w,intercept,sc=safe[protected]
        pred["rank_safe_mix"]=unpack(simulated_head(T["pairs"],T["H"],w,intercept),test)
        cv["rank_safe_mix"]=cutoff(sc,lab)
        # Check this approximate evaluation on a physically edited checkpoint.
        path=o.cache/"esci"/"verifier-head-protected.onnx"
        changed_safe,_=materialize(model,path,w,intercept)
        probe=[T["pairs"][j] for j in range(96)]
        z,h=run(probe,model,tok,o.threads)
        actual,_=run(probe,path,tok,o.threads,want_hidden=False)
        sim=simulated_head(probe,h,w,intercept)
        safe_replay={"changed":changed_safe,"max_abs":float(np.max(abs(actual-sim))),"pairs":len(probe),
                     "weight":w.tolist(),"bias":intercept}
    else:
        safe_replay=None
    ref="ce" if o.cross_only else "cosine"
    baseline=query_metrics(pred[ref],test)
    result={"source":"ESCI US small version","test_offset":250,"encoder_id":"MS MARCO MiniLM-L6-v2",
            "query_counts":{k:len(B["titles"]) for k,B in P.items()},"titles":len(docs),
            "pair_counts":{k:{str(y):int((B["labels"]==y).sum()) for y in range(4)} for k,B in P.items()},
            "train_test_overlap_purged":overlap,"candidate_heads":val,"chosen":chosen,
            "four_way_probe_recipe":{"class_order":four.classes_.tolist(),
                "weight":(four.coef_/teacher.scale_[None,:]).tolist(),
                "bias":(four.intercept_-(four.coef_/teacher.scale_[None,:])@teacher.mean_).tolist()},
            "checkpoint":{"changes":changed,"replay_error_vs_decoded_float":error,
                          "replay_error_vs_dynamic_simulator":max_replay_error,
                          "weight":weight.tolist(),"bias":bias},
            "calibrated_validation_gate":{k:gate(s,lab,cv[k]) for k,s in
                {**{k:V[k] for k in other},"tuned_head":unpack(v,lab)}.items()},
            "protected_blend":{"validation":safe_val,"winner":protected,"replay":safe_replay},
            "frozen_thresholds":cv,"matched_retention_diagnostic":matched_report(pred,test),
            "slices":slices(T,docs,pred,cv),
            "test":{k:{"gate":gate(s,test,cv[k]),"ranking":record(query_metrics(s,test),baseline),
                      "vs_pretrained_ce":gate_paired(s,T["ce"],test,cv[k],cv["ce"]),
                      "vs_embedding_or_ce":gate_paired(s,pred[ref],test,cv[k],cv[ref])}
                    for k,s in pred.items()}}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json")
    p.write_text(json.dumps(result,indent=2)+"\n");p.replace(o.out)
    print("chosen",chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("results/semantic_verifier/results.json"))
    p.add_argument("--cross-only",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    main(p.parse_args())
