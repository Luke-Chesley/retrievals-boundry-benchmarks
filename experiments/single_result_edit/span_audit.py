"""Verify the assumptions of an exact-score locality argument for final bias edits."""
import argparse
import json
from pathlib import Path
import numpy as np

from run import unit
from wands_transfer import data, held_out, wands_embeddings


def main(o):
    Q,D,_,_,_,_=data(o.cache)
    q,d=wands_embeddings(o.cache,Q,D,o.threads)
    h=d.astype(np.float64)
    s=np.sqrt(np.maximum(0.,np.linalg.eigvalsh(h.T@h)))
    subset=np.array([i for i,x in enumerate(Q) if held_out(x)])
    r=unit(q[subset].astype(np.float64))
    m=np.abs(r@r.T)
    np.fill_diagonal(m,1)
    i,j=np.unravel_index(np.argmin(m),m.shape)
    out={"query_count":len(r),"document_count":len(h),"embedding_dim":h.shape[1],
         "document_embedding_rank_relative_tol_1e-8":int(np.sum(s>s[-1]*1e-8)),
         "min_singular_value":float(s[0]),"max_singular_value":float(s[-1]),
         "example_noncollinear_query_abs_dot":float(m[i,j]),
         "scope":"exact real-valued equality of all scores for at least two noncollinear protected queries; one global final LayerNorm bias vector only"}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    p=o.out.with_suffix(".partial.json");p.write_text(json.dumps(out,indent=2)+"\n");p.replace(o.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("experiments/single_result_edit/span.json"))
    p.add_argument("--threads",type=int,default=1)
    main(p.parse_args())
