"""Find fit-only bad incumbents whose removal actually improves the final head."""
import hashlib
import json
import numpy as np



def admissible_removal(before, removal_only, with_filler, labels):
    """Require benefit even without the filler, and preserve Exact in either case."""
    def grade(h):
        return (sum(labels.get(j)==3 for j in h),-sum(labels.get(j)==0 for j in h))
    base=grade(before)
    return all(grade(h)[0]>=base[0] and grade(h)[1]>base[1] for h in (removal_only,with_filler))


def fit_evictions(opt, ranked, texts, labels):
    from esci_qat_head_teacher_audit import singleton_scorer
    from esci_layernorm_select_served import replay_key
    from verifier_cache import assets

    audit={i:[int(j) for j in row[449:500] if labels[i].get(j)==0] for i,row in enumerate(ranked)}
    audit={i:m for i,m in audit.items() if m}
    model,token=assets(opt.cache)
    ordinals=list(audit)
    key=replay_key({"baseline":ranked[ordinals,:501]},[texts[i] for i in ordinals],opt.catalog_titles,
                   [labels[i] for i in ordinals],model,token,opt.threads)
    key=hashlib.sha256((key+str(list(audit.values()))).encode()).hexdigest()
    progress=opt.eviction_progress
    rows=[]
    if progress.exists():
        prior=json.loads(progress.read_text())
        if prior["key"]!=key:
            raise ValueError("Fit eviction checkpoint differs from the locked inputs")
        rows=prior["rows"]
    if len(rows)>len(audit):
        raise ValueError("Eviction checkpoint has too many rows")
    score=singleton_scorer(model,token,opt.threads) if len(rows)<len(audit) else None
    for at,(i,targets) in enumerate(audit.items()):
        if at<len(rows):
            if rows[at]["ordinal"]!=i:
                raise ValueError("Fit eviction order changed")
            continue
        old=list(map(int,ranked[i,:500]))
        filler=int(ranked[i,500])
        scores={j:score(texts[i],opt.catalog_titles[j]) for j in targets}
        limit=max(scores.values())
        higher=0
        useful=[]
        for j in old:
            if j not in scores:
                scores[j]=score(texts[i],opt.catalog_titles[j])
            higher+=scores[j]>limit
            if higher>=10:
                break
        if higher<10:
            scores[filler]=score(texts[i],opt.catalog_titles[filler])
            head=lambda rows:sorted(rows,key=lambda j:-scores[j])[:10]
            ref=head(old)
            for j in targets:
                if j not in ref:
                    continue
                remainder=[k for k in old if k!=j]
                if admissible_removal(ref,head(remainder),head([*remainder,filler]),labels[i]):
                    useful.append(j)
        rows.append({"ordinal":i,"useful":useful,"scores":len(scores),"early_exit":higher>=10})
        if (at+1)%4==0 or (at+1)==len(audit):
            tmp=progress.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key":key,"rows":rows},separators=(",",":"))+"\n")
            tmp.replace(progress)
        if (at+1)%8==0 or (at+1)==len(audit):
            print(f"Fit-only eviction audit {at+1}/{len(audit)}",flush=True)
    useful={(r["ordinal"],j) for r in rows for j in r["useful"]}
    rng=np.random.default_rng(189)
    decoys=set()
    strata=[]
    for lo,hi in ((449,470),(470,485),(485,500)):
        bucket=[(i,int(j)) for i,subset in audit.items() for j in ranked[i,lo:hi] if j in subset]
        n=sum(k in useful for k in bucket)
        weak=[k for k in bucket if k not in useful]
        if n>len(weak):
            raise ValueError("Insufficient rank-matched no-utility eviction controls")
        if n:
            decoys.update(weak[j] for j in rng.choice(len(weak),n,replace=False))
        strata.append({"original_ranks":[lo+1,hi],"targets":len(bucket),"useful":n,"matched_no_gain":n})
    pairs=[(i,[int(ranked[i,500])]*len(neg),neg) for i,neg in audit.items()]
    info={"fit_queries_audited":len(audit),"audited_pairs":sum(map(len,audit.values())),
          "total_model_pairs_scored":sum(r["scores"] for r in rows),"early_exit_queries":sum(r["early_exit"] for r in rows),
          "useful_evictions":len(useful),"rank_matched_no_gain_targets":len(decoys),"multiply_fit_weight_by":5,"strata":strata}
    return pairs,useful,decoys,info
