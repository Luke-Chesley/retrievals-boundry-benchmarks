"""Resumably build the pinned full FiQA indexes used by the transfer check."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import dataset, encode


def prepare(cache, model, config, docs, chunk_size, threads):
    fp=hashlib.sha256()
    for t in docs:
        fp.update(t.encode()+b"\0")
    final=cache/"embeddings"/"fiqa"/f"{model}-{config['revision'][:8]}-d-128-{fp.hexdigest()[:16]}.npy"
    if final.exists():
        assert np.load(final,allow_pickle=False,mmap_mode="r").shape==(len(docs),384)
        return
    # Similar lengths in each batch reduce padding without changing text or document IDs.
    order=sorted(range(len(docs)),key=lambda i:(len(docs[i]),i))
    vecs=np.empty((len(order),384),np.float32)
    for at in range(0,len(order),chunk_size):
        indexes=order[at:at+chunk_size]
        tag="fiqa_resume"
        vecs[indexes]=encode(cache,model,config,[docs[i] for i in indexes],False,48,threads,128,tag)
        print(model,"cached",at+len(indexes),"of",len(order),flush=True)
    # Preflight equivalence on a deterministic length-cross-section, including long documents.
    sample=order[::max(1,len(order)//36)]
    reference=encode(cache,model,config,[docs[i] for i in sample],False,48,threads,128,"fiqa_verify")
    np.testing.assert_allclose(vecs[sample],reference,atol=3e-6,rtol=2e-5)
    final.parent.mkdir(exist_ok=True,parents=True)
    pending=final.with_suffix(".partial.npy")
    np.save(pending,vecs,allow_pickle=False)
    pending.replace(final)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--cache",type=Path,default=Path("cache"))
    a.add_argument("--threads",type=int,default=4)
    a.add_argument("--chunk",type=int,default=1536)
    a.add_argument("--models",nargs="+",choices=("bge","e5","minilm"),default=("bge","minilm","e5"))
    o=a.parse_args()
    _,docs,*_=dataset(o.cache,"fiqa")
    config=json.loads(Path("models.json").read_text())
    for model in o.models:
        prepare(o.cache,model,config[model],docs,o.chunk,o.threads)
        print("done",model,"index",flush=True)
