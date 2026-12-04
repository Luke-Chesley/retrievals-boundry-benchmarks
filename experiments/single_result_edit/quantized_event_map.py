"""Map first int8 bin crossings that affect one query and test relevance changes."""
import argparse
import json
from pathlib import Path
import numpy as np

from quantized_index import scalar_quantize
from quantized_plateau import codes
from run import K, physical_beta, rank, raw_vectors, stable_top, top500, unit
from wands_transfer import data, wands_embeddings


def events(raw):
    z=codes(raw).astype(np.int16)
    mx=np.max(abs(raw),axis=1)
    step=mx/127.
    for j in range(raw.shape[1]):
        v=raw[:,j]
        if np.any(abs(v)>=mx):
            continue
        for sign in (-1,1):
            event=sign*((z[:,j]+.5*sign)*step-v)
            scale_cap=mx-sign*v
            conn=np.argsort(event,kind="stable")[:2]
            i,k=conn
            if event[i]<0 or not np.isfinite(event[i]) or event[k]-event[i]<5e-7:
                continue
            allowed=min(event[k],float(np.min(scale_cap)))
            # Stay just inside the one-query region, with headroom
            # before a second query's code or scale can move.
            delta=float(event[i]+min(3e-7,(allowed-event[i])*.25))
            if 0<delta<allowed and delta-event[i]>1e-8:
                yield int(i),j,sign,sign*delta


def score_counts(r0,r1,rel):
    A=set(r1)-set(r0);B=set(r0)-set(r1)
    return {"Exact_added":sum(rel.get(j)==3 for j in A),
            "Exact_removed":sum(rel.get(j)==3 for j in B),
            "Irrelevant_added":sum(rel.get(j)==0 for j in A),
            "Irrelevant_removed":sum(rel.get(j)==0 for j in B),
            "total_added":len(A)}


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache);_,d=wands_embeddings(o.cache,Q,D,o.threads);doc=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    code=codes(raw)
    base=code.astype(np.float32)@doc.T
    frozen=top500(base)
    out={"queries":len(Q),"documents":len(doc),"signed_directions":2*raw.shape[1],
         "isolated_first_events":0,"observed_target_queries":0,"events_with_membership_change":0,
         "events_adding_known_exact":0,"events_removing_known_irrelevant":0,"physical":[],
         "scope":"Retrospective closed-cohort audit, no new queries held out. Conservative: excludes a direction if the edited channel is maximum magnitude for any query."}
    queries=set();candidates=[]
    for i,j,sign,delta in events(raw):
        queries.add(i)
        out["isolated_first_events"]+=1
        new=stable_top(base[i]+sign*doc[:,j],K)
        c=score_counts(frozen[i],new,R[i])
        if c["total_added"]:
            out["events_with_membership_change"]+=1
        if c["Exact_added"]:
            out["events_adding_known_exact"]+=1
        if c["Irrelevant_removed"]:
            out["events_removing_known_irrelevant"]+=1
        if c["Exact_added"]>c["Exact_removed"] or c["Irrelevant_removed"]>c["Irrelevant_added"]:
            candidates.append((i,j,sign,delta,c))
    out["observed_target_queries"]=len(queries)
    for i,j,sign,delta,c in candidates[:o.physical]:
        m=onnx.load(str(ckpt));_,actual=physical_beta(m,j,delta)
        z=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
        c1=codes(z)
        new=top500(c1.astype(np.float32)@doc.T)
        keep=np.arange(len(z))!=i
        real=score_counts(frozen[i],new[i],R[i])
        out["physical"].append({"forecast":c,"real":real,"tensor":"encoder.layer.11.output.LayerNorm.bias","coordinate":j,"stored_delta":actual,
                 "other_query_code_vectors_unchanged":int(np.sum(np.all(c1[keep]==code[keep],axis=1))),
                 "other_query_candidate_lists_unchanged":int(np.sum(np.all(new[keep]==frozen[keep],axis=1)))})
        print(out["physical"][-1],flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/quantized-event-map.json"))
    p.add_argument("--physical",type=int,default=8)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
