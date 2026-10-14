import numpy as np, time
from sim import simulate, pfun
import est1
from scipy.stats import norm
y,s,m=simulate(1,'normal','step196','unif')
r=est1.fit(y,s,verbose=True,return_all=True, K=120, M=200)
print('fit mean',r['mean'],'nll',r['nll'])
# truth
th=r['theta']; w=norm.pdf(th,0.3,0.2); w/=w.sum()
e=r['edges']; mids=np.concatenate([[e[0]-0.05],(e[:-1]+e[1:])/2,[e[-1]+0.05]])
b=np.log(pfun(mids,'step196'))
x0=np.concatenate([np.log(w+1e-300),b])
# evaluate nll at truth: run with maxiter=0? use x0 with maxiter 1
r2=est1.fit(y,s,return_all=True,K=120,M=200,x0=x0,maxiter=1)
print('truth-ish nll',r2['nll'], r2['mean'])
r3=est1.fit(y,s,return_all=True,K=120,M=200,x0=x0,maxiter=5000,verbose=True)
print('from truth start', r3['mean'], r3['nll'])
