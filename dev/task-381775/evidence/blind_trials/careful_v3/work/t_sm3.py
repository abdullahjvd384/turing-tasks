import numpy as np, pandas as pd, time
import selmod3
d=pd.read_csv('../data/literature_1/studies.csv')
M=selmod3.Model(d.estimate.values,d.std_error.values)
comps=[dict(kind='step',c=0.0,w=0),dict(kind='ramp',c=1.3,w=0.5)]
rng=np.random.default_rng(1)
x=M.pack(rng.normal(0,1,M.nb),np.array([0.1,0.5,0.9]),comps)
f,g=M.fobj(x,comps)
for i in [0,5,21,22,23,24,25,26]:
    e=np.zeros_like(x); e[i]=1e-6
    print(i,g[i],(M.fobj(x+e,comps)[0]-M.fobj(x-e,comps)[0])/2e-6)
comps=[dict(kind='step',c=0.0,w=0),dict(kind='step',c=1.25,w=0)]
for lev in [(0.1,0.5,1),(0.3,0.6,1),(0.5,0.8,1)]:
    t0=time.time(); r=M.fit(np.array(lev),comps)
    print(lev,'ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),r['comps'],r['nit'],round(time.time()-t0,1),flush=True)
d=pd.read_csv('../data/literature_2/studies.csv')
M=selmod3.Model(d.estimate.values,d.std_error.values)
for lev,w0 in [((0.2,1),0.5),((0.5,1),1.0)]:
    t0=time.time(); r=M.fit(np.array(lev),[dict(kind='ramp',c=1.8,w=w0)])
    print(lev,'ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),r['comps'],r['nit'],round(time.time()-t0,1),flush=True)
