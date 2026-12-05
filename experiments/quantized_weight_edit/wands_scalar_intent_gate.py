"""Validation-selected query intent routing for a locked physical WANDS BGE scalar."""
import argparse
import json
from pathlib import Path
import re
import tempfile
import numpy as np

LEXICON = {
    "color": frozenset("black white gray grey blue navy green red pink yellow beige brown gold silver purple orange ivory cream walnut".split()),
    "material": frozenset("wood wooden oak pine bamboo wicker rattan leather velvet linen cotton steel metal glass plastic marble".split()),
    "size": frozenset("small large tall short narrow wide twin full queen king compact oversized inch inches foot feet".split()),
    "configuration": frozenset("set pair corner sectional modular wall mounted outdoor indoor foldable folding adjustable portable rotating swiveling swivel".split()),
}

def subsets(texts):
    tokens=[set(re.findall(r"[a-z0-9]+",t.lower())) for t in texts]
    x={name:np.asarray([bool(words&v) for words in tokens]) for name,v in LEXICON.items()}
    x["numeric"]=np.asarray([bool(re.search(r"\d",t)) for t in texts])
    x["any_attribute"]=np.logical_or.reduce(list(x.values()))
    x["no_attribute"]=~x["any_attribute"]
    x["all"]=np.ones(len(texts),dtype=bool)
    x["identity"]=np.zeros(len(texts),dtype=bool)
    return x

def route(base, patched, mask):
    return np.where(mask[:,None],patched,base)

def deltas(qat,old,new,truth,rows):
    a=qat.measure(old,truth,rows)
    b=qat.measure(new,truth,rows)
    d=(b-a).mean(0)
    return {"exact":float(d[0]),"partial":float(d[1]),"ndcg10":float(d[2]),
            "mean_known_irrelevant":float(d[3]),
            "replacements":sum(500-len(set(x)&set(y)) for x,y in zip(old,new))}

def grade_guard(x):
    return (x["exact"]>=-1e-12 and x["partial"]>=-.0025 and x["ndcg10"]>=-.0025
            and x["mean_known_irrelevant"]<=1e-12)

def select(val,fit_counts):
    choices=[(name,v) for name,v in val.items() if name not in ("identity","all")
             and fit_counts[name]>=8 and v["routed"]>=5 and grade_guard(v)
             and (v["exact"]>1e-12 or v["mean_known_irrelevant"]< -1e-12)]
    return min(choices,key=lambda z:(-z[1]["exact"],z[1]["mean_known_irrelevant"],z[1]["replacements"],
                                     z[1]["routed"],z[0]))[0] if choices else "identity"

def quantizer_codes(v, axis):
    scale = np.maximum(np.max(np.abs(v), axis=1), 1e-9)/127
    return np.rint(v[:,axis]/scale).astype(np.int16)

def random_controls(d, mask, code_delta):
    """Compare a frozen rule with random gates matching size, then size within code-shift strata."""
    axes = ("exact", "partial", "ndcg10", "mean_known_irrelevant", "candidate_replacements_per_query")
    rng = np.random.default_rng(171)
    chosen = d[mask].sum(0)/len(d)
    report = {"metrics":axes,"observed":chosen.tolist(),"draws":2000,"seed":171}
    for name, groups in (("size_only", [np.arange(len(d))]),
                         ("size_by_signed_code_change", [np.flatnonzero(code_delta==v)
                              for v in np.unique(code_delta)])):
        counts = [int(mask[g].sum()) for g in groups]
        draws = np.array([sum((d[rng.choice(g,n,replace=False)].sum(0)
                       for g,n in zip(groups,counts)),np.zeros(d.shape[1]))/len(d)
                         for _ in range(report["draws"])])
        report[name] = {"expected":draws.mean(0).tolist(),
                        "random_95_percent_range":np.quantile(draws,[.025,.975],axis=0).tolist(),
                        "fraction_at_least_observed_exact":float(np.mean(draws[:,0]>=chosen[0]-1e-12)),
                        "fraction_at_most_observed_irrelevant":float(np.mean(draws[:,3]<=chosen[3]+1e-12)),
                        "fraction_at_most_observed_churn":float(np.mean(draws[:,4]<=chosen[4]+1e-12))}
    return report

def run(o):
    from fit_wands_cutoff_lp import blocks, candidate_report, forward_raw, materialize, replay_fresh_heads

    qat,cfg,docs,q,titles,y,ckpt,tok,gamma,beta,tensor=blocks(o)
    p=json.loads(o.prune_report.read_text())
    if p["model"]!=o.model or p["catalog_size"]!=len(docs):
        raise ValueError("Wrong locked WANDS benchmark")
    edits=p["methods"]["fit_repair_contribution"]["stored_edits"]
    if len(edits)!=1 or edits[0]["tensor"]!=tensor:
        raise ValueError("Expected one physical scale")
    e=edits[0]
    vector=gamma.copy()
    vector[e["coordinate"]]+=np.float32(e["stored_delta"])
    fit_counts={name:int(mask.sum()) for name,mask in subsets(q["fit"]).items()}
    summaries={}
    result={"scope":"A locked physical query-only edit, scope rules based only on query text. Minimum support in fit; select a rule with validation grade guard; keep identity and unconditional models as controls. Test cohort has been used in previous research, not a new corpus. No raw queries in results.",
            "model":o.model,"model_revision":cfg["revision"],"catalog_size":len(titles),
            "locked_prune_report":o.prune_report.name,"stored_edit":e,"fit_gate_counts":fit_counts}
    with tempfile.TemporaryDirectory(dir=o.cache) as td:
        path=Path(td)/"patch.onnx"
        assert materialize(ckpt,path,vector,beta)==1
        for cohort in ("val","test"):
            old_raw=forward_raw(ckpt,tok,cfg,q[cohort],o.threads)
            new_raw=forward_raw(path,tok,cfg,q[cohort],o.threads)
            old=qat.score_ranks(old_raw,docs,127,500)
            new=qat.score_ranks(new_raw,docs,127,500)
            gates=subsets(q[cohort])
            if cohort=="val":
                ids=range(len(old))
                for name,mask in gates.items():
                    summaries[name]={"routed":int(mask.sum()),**deltas(qat,old,route(old,new,mask),y[cohort],ids)}
                chosen=select(summaries,fit_counts)
                result["validation"]={"queries":len(old),"trials":summaries,"candidate_selected_gate":chosen}
                print("validation gate:",chosen,summaries[chosen],flush=True)
            mask=gates[chosen]
            routed=route(old,new,mask)
            assert np.array_equal(routed[~mask],old[~mask])
            arms={"identity":old,"unconditional":new,"gated":routed}
            if cohort=="test":
                cand=candidate_report(qat,arms,y[cohort],range(len(old)))
                cand["metrics"][1]="Partial recall@500"
                if cand["by_arm"]["unconditional"]!=p["held_out"]["by_arm"]["fit_repair_contribution"]:
                    raise ValueError("Physical replay disagrees with locked single weight")
                result["held_out"]={"routed":int(mask.sum()),"ordered_identity_outside_gate":int((~mask).sum()),
                                    "candidate":cand}
                ids=range(len(old))
                per_query=qat.measure(new,y[cohort],ids)-qat.measure(old,y[cohort],ids)
                swaps=[500-len(set(a)&set(b)) for a,b in zip(old,new)]
                axis=e["coordinate"]
                step=quantizer_codes(new_raw,axis)-quantizer_codes(old_raw,axis)
                result["held_out"]["random_gate_controls"]=random_controls(np.c_[per_query,swaps],mask,step)
                # The frozen comparison uses one common full batch sequence. Separately
                # verify what happens if the altered model only sees in-scope queries.
                serving={"queries":int(mask.sum()),"ordered_match":0,"membership_match":0,
                         "max_raw_abs_delta":0.0}
                if mask.any():
                    narrow_raw=forward_raw(path,tok,cfg,[t for t,keep in zip(q[cohort],mask) if keep],o.threads)
                    narrow=qat.score_ranks(narrow_raw,docs,127,500)
                    serving["max_raw_abs_delta"]=float(np.max(np.abs(narrow_raw-new_raw[mask])))
                    serving["ordered_match"]=int(np.sum(np.all(narrow==new[mask],axis=1)))
                    serving["membership_match"]=sum(set(a)==set(b) for a,b in zip(narrow,new[mask]))
                result["held_out"]["route_only_rebatch_replay"]=serving
            else:
                result["validation"]["ordered_identity_outside_gate"]=int((~mask).sum())
            result[cohort+"_heads"]=replay_fresh_heads(o.cache,o.threads,arms,q[cohort],titles,y[cohort],
                       o.progress.with_name(o.progress.stem+"-"+cohort+o.progress.suffix) if o.progress else None,
                       "wands_gate_"+cohort,True)
            if cohort=="val":
                a=result["val_heads"]["by_arm"]
                result["validation"]["passes_final_head_guard"] = (
                  a["gated"]["known_exact"]>=a["identity"]["known_exact"] and
                  a["gated"]["known_irrelevant"]<=a["identity"]["known_irrelevant"] and
                  (a["gated"]["known_exact"],a["gated"]["known_irrelevant"]) !=
                  (a["identity"]["known_exact"],a["identity"]["known_irrelevant"]))
    tmp=o.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    tmp.replace(o.out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("bge",),default="bge")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--prune-report",type=Path,required=True)
    p.add_argument("--progress",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
