import numpy as np, time
from sim import simulate
import est4
from scipy.optimize import minimize
y,s,m=simulate(21,'normal','logistic','mid')
pr=est4.Problem(y,s)
r=pr.fit([1.0],[],[])
print('nc0',r['ll'],r['mean'],r['nit'],r['msg'])
lev=[0.15,1.0]
r1=pr.fit(np.array([0.3,1.0]),np.array([1.0]),np.array([0.03]))
print('nc1',r1['ll'],r1['mean'],r1['nit'],r1['msg'],r1['levels'],r1['c'],r1['wd'])
x=r1['x'].copy()
for rep in range(3):
    res=minimize(lambda z: pr.fobj(z,1),x,jac=True,method='L-BFGS-B',options=dict(maxiter=5000,maxfun=10000,ftol=1e-15,gtol=1e-12))
    x=res.x; w,b,c,lw=pr.unpack(x,1)
    print(' restart',-res.fun*pr.n,w@pr.theta,res.nit,res.message,np.exp(b-b.max()),c)
