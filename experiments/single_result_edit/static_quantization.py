"""Repeat one-weight locality with fixed per-channel int8 query scales."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from quantized_index import scalar_quantize
from run import physical_beta, rank, raw_vectors, top500, unit
from wands_boundary import metrics
from wands_transfer import data, held_out, normalized_query, wands_embeddings


def ints(q,sc):
    return np.clip(np.rint(q/sc),-127,127).astype(np.int8)


def run(o):
    import onnx
    from tokenizers import Tokenizer
    Q,D,_,R,_,_=data(o.cache)
    _,d=wands_embeddings(o.cache,Q,D,o.threads)
    qdoc=scalar_quantize(d)
    cfg=json.loads(Path("models.json").read_text())["e5"]
    f=o.cache/"models"/("e5-"+cfg["revision"][:8]);ckpt=f/"model.onnx"
    tk=Tokenizer.from_file(str(f/"tokenizer.json"))
    tk.enable_truncation(max_length=64);tk.enable_padding(pad_id=tk.token_to_id("[PAD]"),pad_token="[PAD]")
    raw=raw_vectors(str(ckpt),tk,cfg,Q,o.threads)
    train=[i for i,q in enumerate(Q) if not held_out(q)]
    order=sorted(train,key=lambda i:hashlib.sha256(("quant-static:"+normalized_query(Q[i])).encode()).digest())
    s=np.maximum(np.max(np.abs(raw[order[:32]]),axis=0),1e-7)/127.
    z=ints(raw,s)
    baseline=unit(z.astype(np.float32)*s)@qdoc.T
    held=np.asarray([i for i,x in enumerate(Q) if held_out(x)])
    targets=[]
    for i in order[32:]:
        rank0=np.argsort(-baseline[i],kind="stable")
        for r in range(500,520):
            item=int(rank0[r])
            if R[i].get(item)==3:
                targets.append((r+1,i,item));break
    summary={"scheme":"per-channel int8 query scales fixed on 32 calibration query vectors",
             "float_index_metrics_on_test":np.asarray([metrics(r,R[i]) for i,r in zip(held, top500(unit(raw[held])@d.T))]).mean(0).tolist(),
             "static_quantized_metrics_on_test":np.asarray([metrics(r,R[i]) for i,r in zip(held,top500(baseline[held]))]).mean(0).tolist(),
             "trials":[]}
    for b,i,item in sorted(targets)[:o.targets]:
        g=np.asarray([r for r in range(len(Q)) if r!=i])
        original=qdoc@(z[i].astype(np.float32)*s)
        options=[]
        for j in range(raw.shape[1]):
            for step in (-1,1):
                bound=z[g,j].astype(np.int16)
                change=bound!=127*step
                if not np.any(change):
                    cap=.05
                else:
                    d0=step*((bound[change]+.5*step)*s[j]-raw[g[change],j])
                    cap=max(0.,min(.8,float(d0.min())*.9999))
                if cap<1e-8:continue
                old=int(z[i,j])
                last=int(np.clip(np.rint((raw[i,j]+step*cap)/s[j]),-127,127))
                for n in range(old+step,last+step,step):
                    required=step*((n-.5*step)*s[j]-raw[i,j])+2e-7
                    if 0<required<cap and rank(original+(n-old)*s[j]*qdoc[:,j],item)<=500:
                        options.append((required,j,step*required));break
        y={"before":b,"options":len(options)}
        if options:
            _,j,p=min(options)
            m=onnx.load(str(ckpt));_,a=physical_beta(m,j,p)
            actual=raw_vectors(m.SerializeToString(),tk,cfg,Q,o.threads)
            c=ints(actual,s)
            new=unit(c.astype(np.float32)*s)@qdoc.T
            y.update({"delta":a,"after":rank(new[i],item),
                      "guard_codes_unchanged":int(np.sum(np.all(c[g]==z[g],axis=1))),
                      "guard_scores_bitwise_unchanged":int(np.sum(np.all(new[g]==baseline[g],axis=1)))})
        summary["trials"].append(y)
        print(y["before"],y["options"],flush=True)
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(summary,separators=(",",":"),sort_keys=True)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/static-quantization.json"))
    p.add_argument("--targets",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
