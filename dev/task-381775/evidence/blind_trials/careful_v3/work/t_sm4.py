import numpy as np, pandas as pd, time
import selmod4
from sim import simulate
y,s,m=simulate(203,'heavy','onesided','high',npub=3000)
M=selmod4.Model(y,s)
print('K',M.K,'tails',M.ntl,M.ntr,'nG',M.nG)
comps=[dict(kind='step',c=0.0,w=0),dict(kind='ramp',c=1.3,w=0.5),dict(kind='lin',c=2.5,w=0.7)]
rng=np.random.default_rng(1)
g=M.default_g()+rng.normal(0,0.3,M.nG)
x=M.pack(g,np.array([0.1,0.5,0.9,0.7]),comps)
f,gr=M.fobj(x,comps)
idx=[0,5,M.nb,M.nG-1]+list(range(M.nG,len(x)))
for i in idx:
    e=np.zeros_like(x); e[i]=1e-6
    print(i,gr[i],(M.fobj(x+e,comps)[0]-M.fobj(x-e,comps)[0])/2e-6)
