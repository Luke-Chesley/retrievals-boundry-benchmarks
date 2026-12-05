"""Audit composition of two existing MiniLM bytes on a judged WANDS reversal."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from reranker_token_edit import BYTE
from run import stable_top
from semantic_relevance import normalized_query
from verifier_cache import assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def run(o):
    import onnx
    from tokenizers import Tokenizer

    q,titles,_,rel,_,_=data(o.cache)
    qv,dv=wands_embeddings(o.cache,q,titles,o.threads)
    order=sorted((i for i,s in enumerate(q) if held_out(s)),
                 key=lambda i:hashlib.sha256(("rerank-independent-v1:"+normalized_query(q[i])).encode()).digest())
    i=[j for j,s in zip(order,qv[order]@dv.T)
       if any(rel[j].get(int(k))==0 for k in stable_top(s,10))][7]
    ids=stable_top(qv[i]@dv.T,500)
    pairs=[(q[i],titles[j]) for j in ids]
    ckpt,tok=assets(o.cache)
    raw,_=rerank(pairs,ckpt,tok,o.threads,want_hidden=False)
    first=stable_top(raw,len(pairs))
    pos=int(next(j for j in first[10:100] if rel[i].get(int(ids[j]))==3))
    neg=int([j for j in first[:10] if rel[i].get(int(ids[j]))==0][-1])
    keys={"promote":pos,"demote":neg}
    base=np.asarray([rerank([pairs[j]],ckpt,tok,o.threads,want_hidden=False)[0][0] for j in (pos,neg)])
    original=onnx.load(str(ckpt))
    w=next(v for v in original.graph.initializer if v.name==BYTE)
    table=onnx.numpy_helper.to_array(w).copy()
    up=json.loads(o.promote.read_text())["dose_sweep"]["best_absolute_steps"][0]
    down=min(json.loads(o.demote.read_text())["physical"],key=lambda t:t["applied_singleton_change_to_standard_logit"])
    support={k:[*x["parameter"],x["stored_integer_step"]] for k,x in (("promote",up),("demote",down))}
    if support["promote"][:2] == support["demote"][:2]:
        raise ValueError("Need independent coordinates to compose")
    rt=Tokenizer.from_file(str(tok))
    tokens={k:set(rt.encode(*pairs[j]).ids) for k,j in keys.items()}
    out={"byte_steps":support,"negative_coordinate_rule":"largest observed single-byte demotion among physically replayed proposals, even if short of top-ten removal","scoring_scope":"Original standard batch scores plus physical singleton deltas, gated only to the specified query-product pair(s).",
         "both_coordinates_read_by_pair":{k:all(v[0] in t for v in support.values()) for k,t in tokens.items()},"modes":{}}
    ordered_base=stable_top(raw,10)
    for mode,users in [("neither",()),("promote_only",("promote",)),("demote_only",("demote",)),("joint",("promote","demote"))]:
        new=raw.copy()
        if users:
            m=onnx.ModelProto()
            m.CopyFrom(original)
            zi=next(v for v in m.graph.initializer if v.name==BYTE)
            arr=table.copy()
            for k in users:
                r,c,d=support[k]
                arr[r,c]=int(arr[r,c])+d
            zi.CopyFrom(onnx.numpy_helper.from_array(arr,BYTE))
            with tempfile.TemporaryDirectory(dir=o.cache) as tmp:
                p=Path(tmp)/"edited.onnx"
                onnx.save(m,str(p))
                for k in users:
                    ix=keys[k]
                    score,_=rerank([pairs[ix]],p,tok,o.threads,want_hidden=False)
                    new[ix]=np.float32(float(raw[ix])+float(score[0])-float(base[0 if k=="promote" else 1]))
        order1=stable_top(new,len(pairs))
        known=[rel[i].get(int(ids[k]),-1) for k in order1[:10]]
        out["modes"][mode]={"exact_rank":int(np.flatnonzero(order1==pos)[0])+1,"irrelevant_rank":int(np.flatnonzero(order1==neg)[0])+1,
                            "known_exact_top10":known.count(3),"known_irrelevant_top10":known.count(0),
                            "scores_changed":int(np.count_nonzero(new!=raw)),
                            "other_498_scores_changed":int(np.count_nonzero(np.delete(new!=raw,[pos,neg]))),
                            "head_replacements":len(set(order1[:10])-set(ordered_base)),
                            "exact_vs_irrelevant_score_margin":float(new[pos]-new[neg])}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    folder=Path("experiments/single_result_edit")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--promote",type=Path,default=folder/"wands-reranker-promotion-scoped-dose-7.json")
    p.add_argument("--demote",type=Path,default=folder/"wands-reranker-demotion-scoped-7.json")
    p.add_argument("--out",type=Path,default=folder/"wands-reranker-pair-swap-7.json")
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
