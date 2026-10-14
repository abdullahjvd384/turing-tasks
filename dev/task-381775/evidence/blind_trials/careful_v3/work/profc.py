import numpy as np, sys, json
sys.path.insert(0,'../estimator'); import estimate
from bootsim import simulate_boot
seed=int(sys.argv[1]); kind=sys.argv[2]
y,s,truth=simulate_boot('2',seed)
m=estimate.Model(y,s)
r=m.fit(np.array([0.15,1.0]),[dict(kind=kind,c=2.0,w=0.77 if kind=='ramp' else 0.45)])
print('seed',seed,kind,'MLE c %.3f w %.3f lo %.3f ll %.2f mean %.4f true %.4f'%(r['comps'][0]['c'],r['comps'][0]['w'],r['levels'][0],r['ll'],r['mean'],truth),flush=True)
# profile over c: fix c via tight bounds
for c in np.arange(1.80,2.25,0.05):
    comps=[dict(kind=kind,c=c,w=r['comps'][0]['w'])]
    x=m.pack(r['g'],r['levels'],comps)
    bd=m.bounds(comps); j=m.nG+2
    bd[j]=(c,c)
    from scipy.optimize import minimize
    res=minimize(lambda z: m.fobj(z,comps),np.clip(x,[l if l is not None else -np.inf for l,h in bd],[h if h is not None else np.inf for l,h in bd]),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=3000,ftol=1e-10,gtol=1e-7))
    q=m.result(res.x,comps)
    print('  c %.2f ll %.2f dLL %.2f mean %.4f w %.3f lo %.3f'%(c,q['ll'],q['ll']-r['ll'],q['mean'],q['comps'][0]['w'],q['levels'][0]),flush=True)
