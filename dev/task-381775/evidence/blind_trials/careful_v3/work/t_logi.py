import numpy as np
import selmod4
from sim import simulate
y,s,m=simulate(203,'normal','logistic','mid',npub=3000)
M=selmod4.Model(y,s)
comps=[dict(kind='step',c=0.0,w=0),dict(kind='logi',c=1.3,w=0.5),dict(kind='lin',c=2.5,w=0.7)]
rng=np.random.default_rng(1)
g=M.default_g()+rng.normal(0,0.3,M.nG)
x=M.pack(g,np.array([0.1,0.5,0.9,0.7]),comps)
f,gr=M.fobj(x,comps)
for i in [0,5]+list(range(M.nG,len(x))):
    e=np.zeros_like(x); e[i]=1e-6
    print(i,gr[i],(M.fobj(x+e,comps)[0]-M.fobj(x-e,comps)[0])/2e-6)
from scipy.special import expit
r=dict(levels=np.array([0.0,1.0]),comps=[dict(kind='logi',c=0.0,w=0.5)])
tt=np.linspace(-5,5,11); print(np.abs(selmod4.pvals(r,tt)-expit(tt/0.5)).max())
