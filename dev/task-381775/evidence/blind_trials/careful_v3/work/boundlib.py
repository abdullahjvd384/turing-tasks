import numpy as np, sys
from scipy.optimize import minimize
sys.path.insert(0,'../estimator'); import estimate
def fit_bound(m, r):
    comps=r['comps']; x=m.pack(r['g'],r['levels'],comps)
    bd=m.bounds(comps)
    j=m.nG+int(np.argmin(r['levels']))
    bd[j]=(-np.log(10),-np.log(10)); x[j]=-np.log(10)
    lo=np.array([l if l is not None else -np.inf for l,h in bd]); hi=np.array([h if h is not None else np.inf for l,h in bd])
    res=minimize(lambda z: m.fobj(z,comps),np.clip(x,lo,hi),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=3000,ftol=1e-10,gtol=1e-7))
    return m.result(res.x,comps)
