import numpy as np, pandas as pd, time
import selmod2
d=pd.read_csv('../data/literature_1/studies.csv')
M=selmod2.Model(d.estimate.values,d.std_error.values)
nc=2
rng=np.random.default_rng(1)
x=M.pack(rng.normal(0,1,M.nb),np.array([0.1,0.5,1.0]),np.array([0.0,1.3]),np.array([0.05,0.3]))
f,g=M.fobj(x,nc)
for i in [0,5,23,24,25,26,27,28,29,30]:
    e=np.zeros_like(x); e[i]=1e-6
    print(i,g[i],(M.fobj(x+e,nc)[0]-M.fobj(x-e,nc)[0])/2e-6)
for lev in [(0.1,0.5,1),(0.3,0.6,1),(0.15,0.3,1),(0.5,0.8,1)]:
    t0=time.time(); r=M.fit(np.array(lev),np.array([0.0,1.3]),np.array([0.03,0.03]))
    print(lev,'ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),np.round(r['c'],3),np.round(r['wd'],3),r['nit'],round(time.time()-t0,1),flush=True)
