"""Fit structured FFN matrix edits against candidate and reranker margins.

A rank-constrained update is baked into the original dense ONNX initializer.
No residual module, inference-time multiplication, or document re-index.
"""
import numpy as np

from weight_edit import l2


def training_rows(B, g, b):
    qs=l2(B["norm"]*g+b)
    docs=B["doc"]
    for i in B["fit"]:
        s=docs@qs[i]
        idx=np.argsort(-s,kind="stable")[:2000]
        labels=B["labels"][i]
        tail=idx[350:500]
        head=idx[:10]
        side=B["side"][i,idx[:500]]
        served=idx[:500][np.argsort(-side,kind="stable")[:10]]
        for mode,pos,neg in (
                ("boundary",idx[500:],tail),("head",idx[10:180],head),("served",idx[500:],tail)):
            positives=pos[labels[pos]>0][:12]
            if mode=="served":
                threshold=B["side"][i,served[-1]]
                positives=positives[B["side"][i,positives]>=threshold]
            for p in positives[:3]:
                negatives=neg[labels[neg]<labels[p]][-8:]
                if len(negatives):
                    diff=docs[p]-docs[negatives].mean(0)
                    score=np.clip(s[negatives].mean()-s[p]+.008,.003,.12)
                    yield mode,i,diff,score


def projection_menu(bundles,g,b):
    from weight_lab import normalized
    by={}
    for name,B in bundles.items():
        r,a,lengths=B["trace"]
        u,s=normalized(r)
        start=np.r_[0,np.cumsum(lengths)]
        by[name]=B,u,s,a,start,list(training_rows(B,g,b))
    menu={}
    for label,modes in (("boundary",{"boundary"}),("served",{"served","head"}),("balanced",{"boundary","served","head"})):
        selected={n:[x for x in row[-1] if x[0] in modes] for n,row in by.items()}
        selected={n:rows for n,rows in selected.items() if rows}
        if not selected:
            continue
        diffs=np.concatenate([np.stack([row[2]*g for row in rows])/np.sqrt(len(rows))
                              for rows in selected.values()])
        _,_,vh=np.linalg.svd(diffs,full_matrices=False)
        basis=vh[:8].astype(np.float32)
        pairs=[]; goals=[]
        for name,rows in selected.items():
            B,u,s,a,start,_=by[name]
            scale=np.sqrt(len(rows))
            for _,i,d,y in rows:
                lo,hi=start[i:i+2]
                h=u[lo:hi]; v=d*g
                jac=(v-v.mean()-h*(h@v)[:,None]/len(v))/s[lo:hi]
                pairs.append(a[lo:hi].T@(jac@basis.T)/((hi-lo)*scale))
                goals.append(y/scale)
        F=np.array(pairs,np.float64)
        Y=np.array(goals,np.float64)
        # Solve in the smaller primal or dual space, depending on fit sample count.
        for rank in (2,8):
            X=F[:,:,:rank].reshape(len(F),-1)
            for regularization in (3,30):
                reg=regularization*(X*X).sum()/X.shape[1]
                if reg <= 0:
                    continue
                v=(np.linalg.solve(X.T@X+reg*np.eye(X.shape[1]),X.T@Y) if len(X)>X.shape[1]
                   else X.T@np.linalg.solve(X@X.T+reg*np.eye(len(X)),Y))
                L=v.reshape(-1,rank).astype(np.float32)
                R=basis[:rank]
                for scale in (.5,1.5):
                    menu[f"projection_{label}_rank{rank}_l{regularization}_{scale}"]={"pl":L*scale,"pr":R}
    return menu
