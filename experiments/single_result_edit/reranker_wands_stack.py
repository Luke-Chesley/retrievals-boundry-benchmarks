"""Compare globally replacing MiniLM with routing the same composed edits to known pairs."""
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

    r=Path(__file__).parent
    saved={k:iter(json.loads((r/f"wands-reranker-batch-{k}.json").read_text())["cases"])
           for k in ("repair","pair-keyed")}
    q,titles,_,label,_,_=data(o.cache)
    v,d=wands_embeddings(o.cache,q,titles,o.threads)
    held=[i for i,s in enumerate(q) if held_out(s)]
    model, tok=assets(o.cache)
    tk=Tokenizer.from_file(str(tok))
    tk.enable_truncation(max_length=TOKENS,strategy="longest_first")
    staged=[]
    stack={}
    for i,s in zip(held,v[held]@d.T):
        order=stable_top(s,500)
        if not any(label[i].get(int(x))==0 for x in order[:10]):
            continue
        pairs=[(q[i],titles[x]) for x in order]
        old,_=rerank(pairs,model,tok,o.threads,want_hidden=False)
        top=stable_top(old,11)
        bad=[int(j) for j in top[:10] if label[i].get(int(order[j]))==0]
        active=None
        if bad and float(old[bad[-1]]-old[top[10]])<=.30:
            at=bad[-1]
            rows=[set(item.ids) for item in tk.encode_batch(pairs)]
            product_only=rows[at]-set(tk.encode(q[i]).ids)
            guard=set().union(*(row for j,row in enumerate(rows) if j!=at))
            if product_only:
                key="repair" if product_only-guard else "pair-keyed"
                record=next(saved[key])
                assert int(np.flatnonzero(top==at)[0])+1==record["original_rank"]
                found=[t for t in record["physical"] if t["after"]>10 and t["other_scores_changed"]==0]
                if found:
                    t=found[0]
                    idx=tuple(t["parameter"])
                    if idx in stack and stack[idx]!=t["stored_step"]:
                        raise ValueError("Conflicting edits on a shared coordinate")
                    stack[idx]=t["stored_step"]
                    active=at
        staged.append((i,order,pairs,old,active))
    assert all(next(it,None) is None for it in saved.values())

    net=onnx.load(str(model))
    weights=next(p for p in net.graph.initializer if p.name==BYTE)
    before=numpy_helper.to_array(weights).copy()
    table=before.copy()
    for (row,col),step in stack.items():
        table[row,col]=int(table[row,col])+step
    assert int(np.count_nonzero(before!=table))==len(stack)
    weights.CopyFrom(numpy_helper.from_array(table,BYTE))
    result={"global":Counter(),"pair_keyed":Counter()}
    with tempfile.TemporaryDirectory(dir=o.cache) as temp:
        patch=Path(temp)/"stack.onnx"
        onnx.save(net,str(patch))
        for n,(i,order,pairs,old,at) in enumerate(staged,1):
            shared,_=rerank(pairs,patch,tok,o.threads,want_hidden=False)
            keyed=old.copy()
            if at is not None:
                first,_=rerank([pairs[at]],model,tok,o.threads,want_hidden=False)
                last,_=rerank([pairs[at]],patch,tok,o.threads,want_hidden=False)
                keyed[at]=np.float32(float(old[at])+float(last[0])-float(first[0]))
            original=stable_top(old,10)
            truth=label[i]
            for mode,edited in (("global",shared),("pair_keyed",keyed)):
                dest=result[mode]
                current=stable_top(edited,10)
                group="targeted" if at is not None else "untargeted"
                dest[group+"_lists"]+=1
                dest[group+"_membership_changes"]+=int(set(original)!=set(current))
                dest[group+"_ordered_head_changes"]+=int(np.any(original!=current))
                dest[group+"_changed_scores"]+=int(np.count_nonzero(old!=edited))
                dest[group+"_known_exact_before"]+=sum(truth.get(int(order[j]))==3 for j in original)
                dest[group+"_known_exact_after"]+=sum(truth.get(int(order[j]))==3 for j in current)
                dest[group+"_known_irrelevant_before"]+=sum(truth.get(int(order[j]))==0 for j in original)
                dest[group+"_known_irrelevant_after"]+=sum(truth.get(int(order[j]))==0 for j in current)
                if at is not None:
                    dest["known_targets_demoted"]+=int(at not in current)
            if n%10==0:
                print(f"Reranked {n}/{len(staged)} WANDS lists with combined checkpoint",flush=True)
    out={"byte_changes":[[a,b,d] for (a,b),d in sorted(stack.items())],
         "scope":"Same set of independently chosen byte changes, composed in one physical checkpoint. Compare normal global replacement vs adding model-derived singleton deltas only for explicitly keyed target pairs. Both compared to the original standard-batch list; dedicated reader isolation is not used. The cohort fitted the hooks and is not a generalization estimate.",
         "results":{k:dict(v) for k,v in result.items()}}
    o.out.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/wands-reranker-stack.json"))
    p.add_argument("--threads",type=int,default=2)
    main(p.parse_args())
