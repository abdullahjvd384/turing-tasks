import numpy as np, pandas as pd, sys
from scipy.optimize import minimize
sys.path.insert(0,'../estimator'); import estimate
def fit_bound(m, r):
    """refit r with lowest level fixed at 0.1 (log -log10)"""
    comps=r['comps']; x=m.pack(r['g'],r['levels'],comps)
    bd=m.bounds(comps); nc=len(comps)
    j=m.nG+int(np.argmin(r['levels']))
    bd[j]=(-np.log(10),-np.log(10)); x[j]=-np.log(10)
    lo=np.array([l if l is not None else -np.inf for l,h in bd]); hi=np.array([h if h is not None else np.inf for l,h in bd])
    res=minimize(lambda z: m.fobj(z,comps),np.clip(x,lo,hi),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=3000,ftol=1e-10,gtol=1e-7))
    return m.result(res.x,comps)
src=sys.argv[1]
if src.startswith('lit'):
    d=pd.read_csv(f'../data/literature_{src[3:]}/studies.csv'); y,s=d.estimate.values,d.std_error.values; truth=np.nan
else:
    from sim import simulate
    g,p,sk,sd=src.split(':'); y,s,truth=simulate(int(sd),g,p,sk,npub=int(np.random.default_rng(int(sd)).integers(10000,12001)))
m=estimate.Model(y,s)
for spec in sys.argv[2:]:
    lev,comps=eval(spec)
    r=m.fit(np.array(lev),comps); rb=fit_bound(m,r)
    print(src,'true',truth,comps[0]['kind'],'free: ll %.2f mean %.4f lo %.3f | bound: ll %.2f mean %.4f lo %.3f | dLL %.2f'%(r['ll'],r['mean'],r['levels'].min(),rb['ll'],rb['mean'],rb['levels'].min(),r['ll']-rb['ll']),flush=True)
