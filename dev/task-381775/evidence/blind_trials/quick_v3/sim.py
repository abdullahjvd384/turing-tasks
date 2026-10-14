import sys, numpy as np, time
sys.path.insert(0, 'C:/Users/abdul/selpub_trials/quick_v3/estimator')
from estimate import fit
rng = np.random.default_rng(int(sys.argv[1]))
N=60000
# skewed mixture G
th = rng.normal(0.25,0.3,N)
s = 0.1+0.4*rng.beta(1.5,2,N)
y = th + s*rng.standard_normal(N); t=y/s
p = 0.1+0.9/(1+np.exp(-2.5*(t-1.5)))
k = rng.random(N)<p
y,s=y[k][:11000],s[k][:11000]
t0=time.time(); mu,r,pp=fit(y,s)
print('true',th.mean(),'est',mu,'naive',y.mean(),'time',time.time()-t0, r.nit, np.round(pp,2))
