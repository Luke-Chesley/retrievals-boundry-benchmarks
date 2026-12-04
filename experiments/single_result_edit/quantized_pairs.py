"""Try two physical bias entries inside the same closed-cohort int8 guard."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

from quantized_plateau import codes, upper
from quantized_index import scalar_quantize
from run import K, physical_beta, rank, raw_vectors, top500, unit
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def candidates(raw,i,guard):
    v=raw[i]
    maxabs=float(np.max(abs(v)))
    scale=maxabs/127.
    z=codes(v[None,:])[0]
    out=[]
    for j in range(raw.shape[1]):
        if abs(v[j])>=maxabs:continue
        for sign in (-1,1):
            lim=min(upper(raw[guard],j,sign),maxabs-sign*v[j])
            if lim<1e-9:continue
            end=int(np.rint((v[j]+sign*lim)/scale))
            for new in range(int(z[j])+sign,end+sign,sign):
                mag=sign*((new-.5*sign)*scale-v[j])+2e-7
                if 0<mag<lim:
                    out.append((j,sign*mag,int(new-z[j])))
    return out


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    docs=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"));tk.enable_truncation(max_length=64)
    tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    z=codes(raw)
    score=unit(z.astype(np.float32))@docs.T
    train=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(train,key=lambda i:hashlib.sha256(("quant-plateau:"+normalized_query(Q[i])).encode()).digest())
    target=[]
    for i in order[32:]:
        rr=np.argsort(-score[i],kind="stable")
        for r in range(500,520):
            p=int(rr[r])
            if R[i].get(p)==3:
                target.append((r+1,i,p));break
    result={"guard_scope":"whole WANDS cohort, apart from the target query","trials":[]}
    for r,i,item in sorted(target)[:o.targets]:
        g=np.array([j for j in range(len(Q)) if j!=i])
        views=candidates(raw,i,g)
        s=docs@z[i].astype(np.float32)
        good=[]
        for a,b in itertools.combinations(views,2):
            if a[0]==b[0]:
                continue
            r1=rank(s+docs[:,a[0]]*a[2]+docs[:,b[0]]*b[2],item)
            if r1<=K:
                good.append((abs(a[1])+abs(b[1]),a,b))
        ans={"initial_rank":r,"one_axis_legal_code_switches":len(views),
             "pair_options":len(good)}
        if good:
            _,a,b=min(good)
            m=onnx.load(str(ckpt))
            x=[]
            for j,t,_ in (a,b):
                _,actual=physical_beta(m,j,t)
                x.append((j,actual))
            q=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
            zz=codes(q)
            scores=unit(zz.astype(np.float32))@docs.T
            ans["physical"]={"edits":x,"target_rank":rank(scores[i],item),
                      "preserved_guard_scores":int(np.all(scores[g]==score[g],axis=1).sum()),
                      "preserved_guard_codes":int(np.all(zz[g]==z[g],axis=1).sum()),
                      "target_other_scores_changed":int(np.sum(
                          scores[i,np.arange(len(D))!=item]!=score[i,np.arange(len(D))!=item]))}
        result["trials"].append(ans)
        print(r,len(views),len(good),flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    temp=o.out.with_suffix(".partial.json");temp.write_text(json.dumps(result,separators=(",",":"),sort_keys=True)+"\n");temp.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/quantized-pairs.json"))
    p.add_argument("--targets",type=int,default=6)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
