"""Measure the labeled replacement after each documented WANDS byte repair."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np

from reranker_token_edit import BYTE
from run import stable_top
from verifier_cache import TOKENS, assets, run as rerank
from wands_transfer import data, held_out, wands_embeddings


def main(o):
    import onnx
    from onnx import numpy_helper
    from tokenizers import Tokenizer

    root=Path(__file__).parent
    split={"exclusive":root/"wands-reranker-batch-repair.json","pair_keyed":root/"wands-reranker-batch-pair-keyed.json"}
    if o.esci:
        from run import raw_vectors, unit
        from token_two_sided_eligibility import esci_inputs

        split={"exclusive":root/"esci-reranker-batch-repair.json"}
        o.model="e5"
        cfg=json.loads(Path("models.json").read_text())["e5"]
        q,titles,dv,labels,groups=esci_inputs(o,cfg)
        held=sorted(groups["test"])
        folder=o.cache/"models"/("e5-"+cfg["revision"][:8])
        qtok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        qtok.enable_truncation(max_length=128)
        qtok.enable_padding(pad_id=qtok.token_to_id("[PAD]"),pad_token="[PAD]")
        qv=unit(raw_vectors(str(folder/"model.onnx"),qtok,cfg,[q[i] for i in held],o.threads))
    else:
        q,titles,_,labels,_,_=data(o.cache)
        allq,dv=wands_embeddings(o.cache,q,titles,o.threads)
        held=[i for i,s in enumerate(q) if held_out(s)]
        qv=allq[held]
    saved={k:iter(json.loads(p.read_text())["cases"]) for k,p in split.items()}
    model,tokenizer=assets(o.cache)
    tk=Tokenizer.from_file(str(tokenizer))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    source=onnx.load(str(model))
    table=numpy_helper.to_array(next(w for w in source.graph.initializer if w.name==BYTE))
    totals={k:Counter() for k in ("exclusive","pair_keyed","routing_only")}
    d=np.log2(np.arange(2,12))
    gain=lambda g:3. if g==3 else (1. if g==2 else 0.)
    name={-1:"unjudged",0:"irrelevant",1:"complement",2:"partial",3:"exact"}

    def collect(kind,before,after,order,y):
        a,b=stable_top(before,10),stable_top(after,10)
        label=lambda j:y.get(int(order[j]),-1)
        totals[kind]["lists"]+=1
        for n,h in (("before",a),("after",b)):
            totals[kind][f"known_exact_{n}"]+=sum(label(j)==3 for j in h)
            totals[kind][f"known_irrelevant_{n}"]+=sum(label(j)==0 for j in h)
        for j in set(b)-set(a):
            totals[kind]["added_"+name[label(j)]]+=1
        for j in set(a)-set(b):
            totals[kind]["removed_"+name[label(j)]]+=1
        totals[kind]["judged_dcg_delta_sum"]+=float(sum((gain(label(y))-gain(label(x)))/z for x,y,z in zip(a,b,d)))

    for i,score in zip(held,qv@dv.T):
        order=stable_top(score,500)
        if not any(labels[i].get(int(j))==0 for j in order[:10]):
            continue
        pairs=[(q[i],titles[j]) for j in order]
        baseline,_=rerank(pairs,model,tokenizer,o.threads,want_hidden=False)
        h=stable_top(baseline,11)
        wrong=[int(j) for j in h[:10] if labels[i].get(int(order[j]))==0]
        if not wrong:
            continue
        at=wrong[-1]
        if float(baseline[at]-baseline[h[10]]) > .30:
            continue
        rows=[set(x.ids) for x in tk.encode_batch(pairs)]
        candidates=rows[at]-set(tk.encode(q[i]).ids)
        if not candidates:
            continue
        counts=Counter(t for j,rs in enumerate(rows) if j!=at for t in rs)
        exclusive=any(counts[t]==0 for t in candidates)
        kind="exclusive" if exclusive else "pair_keyed"
        if kind not in saved:
            continue
        case=next(saved[kind])
        assert case["original_rank"]==int(np.flatnonzero(h==at)[0])+1
        if exclusive:
            before,_=rerank(pairs,model,tokenizer,o.threads,want_hidden=False,isolate_indices=(at,))
            collect("routing_only",baseline,before,order,labels[i])
        else:
            before=baseline.copy()
        found=[r for r in case["physical"] if r["after"]>10 and r["other_scores_changed"]==0]
        if not found:
            continue
        row,col=found[0]["parameter"]
        step=found[0]["stored_step"]
        m=onnx.ModelProto()
        m.CopyFrom(source)
        w=next(x for x in m.graph.initializer if x.name==BYTE)
        new=table.copy()
        new[row,col]=int(new[row,col])+step
        w.CopyFrom(numpy_helper.from_array(new,BYTE))
        with tempfile.TemporaryDirectory(dir=o.cache) as t:
            patch=Path(t)/"edited.onnx"
            onnx.save(m,str(patch))
            if exclusive:
                after,_=rerank(pairs,patch,tokenizer,o.threads,want_hidden=False,isolate_indices=(at,))
            else:
                first,_=rerank([pairs[at]],model,tokenizer,o.threads,want_hidden=False)
                last,_=rerank([pairs[at]],patch,tokenizer,o.threads,want_hidden=False)
                after=before.copy()
                after[at]=np.float32(float(before[at])+float(last[0])-float(first[0]))
        assert int(np.flatnonzero(stable_top(after,500)==at)[0])+1==found[0]["after"]
        collect(kind,before,after,order,labels[i])
    assert all(next(v,None) is None for v in saved.values())
    out={"totals":{k:dict(v) for k,v in totals.items()},
         "scope":"Replay first physically successful saved recipe per case, preserving each protocol's baseline. Count published WANDS labels only (unjudged is not irrelevant). DCG sums use Exact=3, Partial=1, and other=0. Routing-only separately compares ordinary and isolated inference before editing, over all eight cases."}
    if o.esci:
        out["scope"]="Replay the first verified one-byte recipe in each held-out ESCI isolated-row case. Labels are Exact=3, Partial=1, Complement=0, Irrelevant=0 and unjudged=0 for the displayed DCG. Unjudged and Complement are counted separately from known Irrelevant."
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-replacement-quality.json"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--esci",action="store_true")
    main(p.parse_args())
