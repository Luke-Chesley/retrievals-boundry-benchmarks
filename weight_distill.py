"""Distill a fit-only judged shortlist into the existing final LayerNorm."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def lists(B,g,b,stage):
    """Seed 48-document lists with strongest known matches and near misses."""
    q=(B["norm"][B["fit"]]*g+b)
    scores=q@B["doc"].T
    # Equal mass per dataset is applied after concatenating across fit bundles.
    out=[]
    for i,s in zip(B["fit"],scores):
        labels=B["labels"][i]
        order=np.argsort(-s,kind="stable")
        pos=order[labels[order]>0][:12]
        if not len(pos):
            continue
        if stage=="boundary":
            neg=order[300:800][labels[order[300:800]]==0][:36]
            pos=pos[np.isin(pos,order[300:2000])]
        else:
            neg=order[:500][labels[order[:500]]==0]
            if stage=="served":
                neg=neg[np.argsort(-B["side"][i,neg],kind="stable")]
                # Avoid targeting items that the downstream probe would never rank.
                pos=pos[B["side"][i,pos]>np.quantile(B["side"][i,order[:500]],.9)]
            neg=neg[:36]
        if not len(pos) or len(neg)<36:
            continue
        ix=np.r_[pos,neg]
        y=np.r_[np.exp2(labels[pos].astype(np.float32))-1,np.zeros(len(neg),np.float32)]
        pad=48-len(ix)
        out.append((B["norm"][i],B["doc"][np.r_[ix,np.repeat(ix[-1],pad)]],
                    np.pad(y/y.sum(),(0,pad)),np.arange(48)<len(ix)))
    return out


def distill_menu(bundles,g,b):
    menu={}
    dim=len(g)
    for stage in ("boundary","served","head"):
        sets=[lists(v,g,b,stage) for v in bundles.values()]
        sets=[s for s in sets if s]
        if not sets:
            continue
        w=np.concatenate([np.full(len(s),1/(len(s)*len(sets)),np.float32) for s in sets])
        h,d,y,m=(np.stack(x) for x in zip(*(row for s in sets for row in s)))
        q0=h*g+b
        def project(q):
            size=np.linalg.norm(q,axis=1,keepdims=True)
            return q/np.maximum(size,1e-9),size
        base,_=project(q0)
        temperature=.025
        orig=(d@base[:,:,None])[:,:,0]/temperature
        orig=np.where(m,orig,-1e5)
        anchor=np.exp(orig-logsumexp(orig,axis=1)[:,None])
        for mixing in (.2,.55):
            target=(1-mixing)*anchor+mixing*y
            for reg in (.02,.20):
                def objective(p):
                    dgamma=p[:dim].astype(np.float32)
                    dbeta=p[dim:].astype(np.float32)
                    q,size=project(q0+h*dgamma+dbeta)
                    logits=(d@q[:,:,None])[:,:,0]/temperature
                    logits=np.where(m,logits,-1e5)
                    z=logsumexp(logits,axis=1)
                    prob=np.exp(logits-z[:,None])
                    err=prob-target
                    grad=((err[:,None,:]@d)[:,0,:])*w[:,None]/temperature
                    grad=(grad-q*(grad*q).sum(1,keepdims=True))/size
                    value=w@(z-(target*logits).sum(1))+.5*reg*(p@p)
                    return value,np.r_[(grad*h).sum(0),grad.sum(0)].astype(np.float64)+reg*p
                sol=minimize(objective,np.zeros(2*dim),method="L-BFGS-B",jac=True,
                             options=dict(maxiter=55,gtol=1e-6))
                assert np.isfinite(sol.x).all()
                edit=sol.x.astype(np.float32)
                for a in (.75,1.5,3.):
                    menu[f"distill_{stage}_mix{mixing}_reg{reg}_{a}"]={"g":a*edit[:dim],"b":a*edit[dim:]}
    return menu
