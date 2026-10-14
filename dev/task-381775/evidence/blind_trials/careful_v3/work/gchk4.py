import numpy as np
from sim import simulate
import est4
y,s,m=simulate(1,'normal','logistic','mid',npub=2000)
pr=est4.Problem(y,s,K=40)
rng=np.random.default_rng(0)
x=np.concatenate([rng.normal(0,0.5,40),[-2,0.1,-0.5],[0.3,1.7],np.log([0.3,0.1])])
f,g=pr.fobj(x,2)
for i in [0,5,39,40,41,42,43,44,45,46]:
    e=np.zeros_like(x); e[i]=1e-6
    print(i, g[i], (pr.fobj(x+e,2)[0]-pr.fobj(x-e,2)[0])/2e-6)
