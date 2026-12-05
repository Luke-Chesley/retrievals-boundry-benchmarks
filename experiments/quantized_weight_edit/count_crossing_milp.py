"""Optimize a count of predicted boundary crossings instead of mean hinge slack."""
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def fit_crossings(margins, gradient, guard, guard_grad, support, budget, reserve=.001, cap=.08, seconds=4.):
    """Keep an auditable mixed-integer incumbent; a timeout is not an optimum."""
    a=np.asarray(gradient[:,support],dtype=np.float64)
    g=np.asarray(guard_grad[:,support],dtype=np.float64)
    dim=len(support)
    max_move=np.minimum(budget*np.max(np.abs(a),axis=1),cap*np.sum(np.abs(a),axis=1))
    useful=margins+max_move>=reserve-1e-9
    a=a[useful]
    slack=np.asarray(margins[useful]-reserve,dtype=np.float64)
    n=len(a)
    edit=np.zeros(gradient.shape[1],np.float32)
    diag={"fit_reachable_bound":n,"solver_status":0,"mip_gap":0.,"solver_crossings":0}
    if not n:
        return edit,diag
    # z=1 requires score margin >= reserve. z=0 does not restrict a feasible edit.
    big_m=np.maximum(0.,max_move[useful]-slack)+1e-8
    repairs=sparse.hstack((sparse.csr_matrix(np.c_[-a,a]),sparse.diags(big_m)),format="csr")
    guards=sparse.hstack((sparse.csr_matrix(np.c_[-g,g]),sparse.csr_matrix((len(g),n))),format="csr")
    l1=sparse.csr_matrix(np.r_[np.ones(2*dim),np.zeros(n)][None,:])
    bounds=Bounds(np.zeros(2*dim+n),np.r_[np.full(2*dim,cap),np.ones(n)])
    constr=LinearConstraint(sparse.vstack((repairs,guards,l1),format="csc"),
                            -np.inf,np.r_[slack+big_m,.25*np.maximum(guard,0.),budget])
    res=milp(np.r_[np.full(2*dim,1e-3),-np.ones(n)],integrality=np.r_[np.zeros(2*dim),np.ones(n)],
             bounds=bounds,constraints=constr,options={"time_limit":seconds,"mip_rel_gap":.025})
    diag["solver_status"]=int(res.status)
    gap=getattr(res,"mip_gap",None)
    diag["mip_gap"]=float(gap) if gap is not None and np.isfinite(gap) else None
    if res.x is not None:
        x=np.asarray(res.x)
        d=x[:dim]-x[dim:2*dim]
        guard_ok=np.all(g@d>=-.25*np.maximum(guard,0.)-2e-7)
        if guard_ok and np.abs(d).sum()<=budget+2e-7:
            edit[support]=d
    diag["solver_crossings"]=int(np.sum(margins+gradient@edit>=reserve-2e-7))
    return edit,diag
