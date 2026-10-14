import numpy as np, pandas as pd, sys
from scipy.optimize import minimize
sys.path.insert(0,'../estimator'); import estimate
d=pd.read_csv('../data/literature_2/studies.csv'); y,s=d.estimate.values,d.std_error.values
m=estimate.Model(y,s)
for kind,w0 in [('ramp',0.77),('logi',0.45)]:
    r=m.fit(np.array([0.15,1.0]),[dict(kind=kind,c=2.0,w=w0)])
    for fl in [0.1,0.125,0.15,0.175,0.2,0.25,0.3]:
        comps=r['comps']; x=m.pack(r['g'],r['levels'],comps); bd=m.bounds(comps); j=m.nG
        bd[j]=(np.log(fl),np.log(fl)); x[j]=np.log(fl)
        lo=np.array([l if l is not None else -np.inf for l,h in bd]); hi=np.array([h if h is not None else np.inf for l,h in bd])
        res=minimize(lambda z: m.fobj(z,comps),np.clip(x,lo,hi),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=3000,ftol=1e-10,gtol=1e-7))
        q=m.result(res.x,comps)
        print(kind,'floor %.3f dLL %.2f mean %.4f c %.3f w %.3f'%(fl,r['ll']-q['ll'],q['mean'],q['comps'][0]['c'],q['comps'][0]['w']),flush=True)
