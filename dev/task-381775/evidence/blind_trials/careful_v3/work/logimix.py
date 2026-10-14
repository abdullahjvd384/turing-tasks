import numpy as np
from scipy.special import ndtr, expit
from scipy.optimize import least_squares
x=np.linspace(0,15,1201)   # symmetric: fit on x>=0
f=expit(x)
for K in [4,5,6]:
    best=None
    for trial in range(4):
        rng=np.random.default_rng(trial)
        s0=np.sort(rng.uniform(0.15,1.0,K))
        def res(th):
            p=np.exp(th[:K]); p/=p.sum(); s=np.exp(th[K:])
            return (ndtr(np.outer(x,s))@p - f)
        r=least_squares(res,np.concatenate([np.zeros(K),np.log(s0)]),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=4000)
        err=np.abs(r.fun).max()
        if best is None or err<best[0]: best=(err,r.x)
    p=np.exp(best[1][:K]); p/=p.sum(); s=np.exp(best[1][K:])
    print(K,'maxerr',best[0]); print(' p=',repr(p)); print(' s=',repr(s),flush=True)
