"""Refit exactly two fixed byte coordinates to more than one query wording."""
from pathlib import Path
import tempfile

import numpy as np


def joint_head_margin(negative_scores, positive_scores, ninth_other, tenth_other):
    """Positive iff the desired target enters and the bad target stays out (strict ties)."""
    return np.minimum(np.minimum(positive_scores[None,:]-tenth_other,ninth_other-negative_scores[:,None]),
                      positive_scores[None,:]-negative_scores[:,None])


def refit(worker, pairs, indexes, original_steps):
    import onnx

    from reranker_token_edit import BYTE
    from run import stable_top
    from verifier_cache import run as rerank

    at,pos=indexes
    table=worker.table
    source_query=pairs[at][0]
    variants={"original":source_query,"question_mark":source_query+"?",
              "exclamation":source_query+"!","show_me":"show me "+source_query,
              "please":"please "+source_query,"quoted":'"'+source_query+'"'}
    fit=("original","question_mark")
    candidates=[list(range(-int(table[row,col]),256-int(table[row,col]))) for row,col,_ in original_steps]
    support=[v[:2] for v in original_steps]
    data={}
    grids={}
    for name,q in variants.items():
        p=[(q,d) for _,d in pairs]
        raw,_=rerank(p,worker.model,worker.tokenizer,worker.o.threads,want_hidden=False)
        other=np.delete(raw,indexes)
        cut9,cut10=np.sort(other)[-9:-11:-1]
        data[name]=(p,raw)
        if name not in fit:
            continue
        encodings=[worker.tk.encode(*p[j]) for j in indexes]
        if any(support[1-k][0] in z.ids for k,z in enumerate(encodings)):
            return {"skip":"The two rows are not disjoint on the two fitted inputs; independent scalar grid does not apply."}
        values=[]
        for j,encoding,options,(row,col) in zip(indexes,encodings,candidates,support):
            ids=np.asarray([encoding.ids],np.int64)
            loc=np.flatnonzero(ids[0]==row)
            if not len(loc):
                return {"skip":"Nominated row no longer reaches the old target after tokenization"}
            change=np.zeros((1,len(encoding.ids),table.shape[1]),np.float32)
            feed={"input_ids":ids,"attention_mask":np.asarray([encoding.attention_mask],np.int64),
                  "token_type_ids":np.asarray([encoding.type_ids],np.int64),"word_byte_delta":change}
            feed={k:v for k,v in feed.items() if k in worker.args}
            zero=float(worker.session.run(["logits"],feed)[0].reshape(-1)[0])
            vals=[]
            for d in options:
                change[0,loc,col]=np.float32(d*worker.scale)
                vals.append(float(raw[j])+float(worker.session.run(["logits"],feed)[0].reshape(-1)[0])-zero)
            values.append(np.array(vals))
        neg,posv=values
        grids[name]=joint_head_margin(neg,posv,cut9,cut10)
    joint=np.minimum.reduce([grids[k] for k in fit])
    where=list(zip(*np.where(joint>0)))
    old_index=tuple(c.index(s[2]) for c,s in zip(candidates,original_steps))
    out={"choices_per_coordinate":[len(c) for c in candidates],"fitted_wordings":list(fit),
         "tested_joint_doses":int(joint.size),"predicted_jointly_passing":len(where),
         "original_bytes":original_steps,
         "original_fit_margins":{k:float(grids[k][old_index]) for k in fit},
         "cases":{}}
    if not where:
        return out
    best=min(where,key=lambda ij:(sum(abs(c[k]) for c,k in zip(candidates,ij)),
                                  max(abs(c[k]) for c,k in zip(candidates,ij)),
                                  -joint[ij],ij))
    selected=[[*coord,c[k]] for coord,c,k in zip(support,candidates,best)]
    out["selected_bytes"]=selected
    out["best_fit_margin"]=float(joint[best])
    for mode, recipe in (("original_recipe",original_steps),("refit_recipe",selected)):
        m=onnx.ModelProto()
        m.CopyFrom(worker.source)
        w=next(a for a in m.graph.initializer if a.name==BYTE)
        new=table.copy()
        for row,col,dose in recipe:
            new[row,col]=int(new[row,col])+dose
        w.CopyFrom(onnx.numpy_helper.from_array(new,BYTE))
        with tempfile.TemporaryDirectory(dir=worker.o.cache) as t:
            edited=Path(t)/"worded.onnx"
            onnx.save(m,str(edited))
            for name,(p,raw) in data.items():
                after=raw.copy()
                for j in indexes:
                    a,_=rerank([p[j]],worker.model,worker.tokenizer,worker.o.threads,want_hidden=False)
                    b,_=rerank([p[j]],edited,worker.tokenizer,worker.o.threads,want_hidden=False)
                    after[j]=np.float32(float(raw[j])+float(b[0])-float(a[0]))
                ranks=lambda x:[int(np.flatnonzero(stable_top(x,len(x))==j)[0])+1 for j in indexes]
                dest=out["cases"].setdefault(name,{"baseline":ranks(raw),"used_for_fit":name in fit})
                dest[mode]={"negative_positive_ranks":ranks(after),
                            "other_scores_changed":int(np.count_nonzero(np.delete(raw!=after,indexes)))}
    return out


def summarize(cases):
    """Summarize paired wording replays without labeling untreated cases as refit wins."""
    from collections import Counter

    totals=Counter()
    by_wording={}
    good=lambda v: v[0]>10>=v[1]
    for c in cases:
        record=c.get("wording_refit")
        if record is None:
            continue
        totals["attempted"]+=1
        if "skip" in record:
            totals["skipped_cross_read_or_missing_row"]+=1
            continue
        if not record.get("selected_bytes"):
            totals["no_same_coordinate_solution"]+=1
            continue
        fit=[x for x in record["cases"].values() if x["used_for_fit"]]
        totals["physically_successful_fit"]+=int(all(good(x["refit_recipe"]["negative_positive_ranks"]) for x in fit))
        totals["single_active_byte_refits"]+=int(sum(v[2]!=0 for v in record["selected_bytes"])==1)
        for name,x in record["cases"].items():
            starts_good=good(x["baseline"])
            original_good=good(x["original_recipe"]["negative_positive_ranks"])
            refit_good=good(x["refit_recipe"]["negative_positive_ranks"])
            stats=by_wording.setdefault(name,Counter())
            stats.update({"cases":1,"original_goal":int(original_good),"refit_goal":int(refit_good),
                          "baseline_goal":int(starts_good),
                          "original_regressions":int(starts_good and not original_good),
                          "refit_regressions":int(starts_good and not refit_good)})
            if not x["used_for_fit"]:
                totals.update({"unused_wording_cases":1,"unused_baseline_not_in_goal":int(not starts_good),
                               "unused_original_reached_for_baseline_failure":int(not starts_good and original_good),
                               "unused_refit_reached_for_baseline_failure":int(not starts_good and refit_good),
                               "unused_original_regressions":int(starts_good and not original_good),
                               "unused_refit_regressions":int(starts_good and not refit_good)})
    return {"refits":dict(totals),"wordings_for_cases_with_refitted_doses":{k:dict(v) for k,v in by_wording.items()}}
