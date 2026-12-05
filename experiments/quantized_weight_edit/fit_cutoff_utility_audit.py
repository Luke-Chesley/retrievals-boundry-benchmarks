"""Find fit-only cutoff misses with isolated downstream utility and matched decoys."""
import hashlib
import json

import numpy as np

from fit_boundary_margin_lp import LAB
from esci_qat_head_teacher_audit import singleton_scorer
from esci_layernorm_select_served import replay_key
from verifier_cache import assets


def fit_utility(opt, ranked, positives, texts, labels):
    # Predeclared locality window. Ignore lower-ranked opportunities in this pilot.
    audit={i:[int(j) for j in ranked[i,500:560] if j in targets]
           for i,targets in positives.items()}
    audit={i:m for i,m in audit.items() if m}
    model,token=assets(opt.cache)
    # Include the actual shortlist, candidate ranks, model/tokenizer, and labels.
    ordinals=list(audit)
    keys={"baseline":ranked[ordinals,:560]}
    key=replay_key(keys,[texts[i] for i in ordinals],opt.catalog_titles,[labels[i] for i in ordinals],
                   model,token,opt.threads)
    key=hashlib.sha256((key+str(list(audit.values()))).encode()).hexdigest()
    progress=opt.teacher_progress
    rows=[]
    if progress.exists():
        prior=json.loads(progress.read_text())
        if prior["key"]!=key:
            raise ValueError("Fit teacher checkpoint differs from the locked inputs")
        rows=prior["rows"]
    if len(rows)>len(audit):
        raise ValueError("Teacher checkpoint has too many rows")
    score=singleton_scorer(model,token,opt.threads) if len(rows)<len(audit) else None
    for at,(i,targets) in enumerate(audit.items()):
        if at<len(rows):
            if rows[at]["ordinal"]!=i:
                raise ValueError("Fit eligibility order changed")
            continue
        truth=labels[i]
        old=list(map(int,ranked[i,:500]))
        scores={j:score(texts[i],opt.catalog_titles[j]) for j in targets}
        limit=max(scores.values())
        outrank=0
        assessed=[]
        for j in old[:-1]:
            scores[j]=score(texts[i],opt.catalog_titles[j])
            outrank+=scores[j]>limit
            if outrank>=10:
                break
        if outrank<10:
            j=old[-1]
            scores[j]=score(texts[i],opt.catalog_titles[j])
            base=sorted(old,key=lambda k:-scores[k])[:10]
            n=sum(truth.get(k)==3 for k in base)
            for j in targets:
                current=sorted([*old[:-1],j],key=lambda k:-scores[k])[:10]
                if sum(truth.get(k)==3 for k in current)>n:
                    assessed.append(j)
        rows.append({"ordinal":i,"useful":assessed,"scores":len(scores),"early_exit":outrank>=10})
        if (at+1)%4==0 or (at+1)==len(audit):
            tmp=progress.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key":key,"rows":rows},separators=(",",":"))+"\n")
            tmp.replace(progress)
        if (at+1)%8==0 or (at+1)==len(audit):
            print(f"Fit-only utility audit {at+1}/{len(audit)}",flush=True)
    useful={(r["ordinal"],j) for r in rows for j in r["useful"]}
    # Same per-rank-bin count as positives. Decoys tested but produced no known gain.
    decoys=set()
    rng=np.random.default_rng(189)
    strata=[]
    for lo in (500,520,540):
        avoid={k for k in useful}
        buckets=[(i,int(j)) for i,subset in audit.items() for j in ranked[i,lo:lo+20] if j in subset]
        n=sum(b in useful for b in buckets)
        weak=[b for b in buckets if b not in avoid]
        if n>len(weak):
            raise ValueError("Insufficient rank-matched no-gain controls")
        if n:
            decoys.update(weak[i] for i in rng.choice(len(weak),n,replace=False))
        strata.append({"original_ranks":[lo+1,lo+20],"targets":len(buckets),"useful":n,"matched_no_gain":n})
    info={"fit_queries_audited":len(audit),"audited_pairs":sum(map(len,audit.values())),
          "total_model_pairs_scored":sum(r["scores"] for r in rows),"early_exit_queries":sum(r["early_exit"] for r in rows),
          "known_head_gain_targets":len(useful),"rank_matched_no_gain_targets":len(decoys),
          "multiply_fit_weight_by":5,"strata":strata}
    return useful,decoys,info
