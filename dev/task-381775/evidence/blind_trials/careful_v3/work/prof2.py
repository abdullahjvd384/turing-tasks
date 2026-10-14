import numpy as np, pandas as pd, time, sys
sys.path.insert(0,'../estimator'); import estimate
for lit,lev,comps in [(1,[0.1,0.45,1],[dict(kind='step',c=0.0,w=0),dict(kind='step',c=1.3,w=0)]),(2,[0.15,1],[dict(kind='ramp',c=2.0,w=0.77)]),(3,[0.25,1],[dict(kind='step',c=2.8,w=0)])]:
    d=pd.read_csv(f'../data/literature_{lit}/studies.csv')
    for nb,Kc in [(22,100),(40,140)]:
        for ftol in [1e-9,1e-10,1e-11]:
            M=estimate.Model(d.estimate.values,d.std_error.values,nb=nb,Kc=Kc,ftol=ftol)
            t0=time.time(); M.nfev=0
            r=M.fit(np.array(lev),comps)
            print(lit,nb,ftol,'t %.1f nfev %d ll %.3f mean %.5f'%(time.time()-t0,M.nfev,r['ll'],r['mean']),flush=True)
