import numpy as np, sys, time
from scipy.optimize import minimize
import selmod4
from sim import simulate
g,p,sk=sys.argv[1:4]; seeds=[int(x) for x in sys.argv[4].split(',')]
lev_t,comps_t=eval(sys.argv[5]); kw=eval(sys.argv[6]) if len(sys.argv)>6 else {}
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk, npub=int(np.random.default_rng(sd).integers(10000,12001)))
    M=selmod4.Model(y,s,**kw)
    r=M.fit(np.array(lev_t),comps_t)
    # G-only fit at the true p
    x=M.pack(r['g'],np.array(lev_t),comps_t); nG=M.nG; xp=x[nG:].copy()
    def fG(a):
        o,gg=M.fobj(np.concatenate([a,xp]),comps_t); return o,gg[:nG]
    rr=minimize(fG,x[:nG],jac=True,method='L-BFGS-B',options=dict(maxiter=5000,ftol=1e-14,gtol=1e-10))
    xt=np.concatenate([rr.x,xp]); llt=M.loglik(xt,comps_t); wt=M.G_from(rr.x)
    print(sd,'MLE ll %.2f mean %.4f lev %s | truth-p ll %.2f mean %.4f | LR %.2f | true %.3f'%(r['ll'],r['mean'],np.round(r['levels'],3),llt,wt@M.theta,2*(r['ll']-llt),m),[(c['kind'],round(c['c'],3),round(c['w'],3)) for c in r['comps']],flush=True)
