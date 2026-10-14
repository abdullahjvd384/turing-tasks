import numpy as np, pandas as pd, time
import core2
d=pd.read_csv('../data/literature_1/studies.csv')
D=core2.Data(d.estimate.values,d.std_error.values)
nc=2
xp=D.pack_p(np.array([0.1,0.5,1.0]),np.array([0.0,1.3]),np.array([0.03,0.3]))
pt,Qm,_=D.p_eval(xp,nc)
t0=time.time(); w,ll,it=D.solve_G(Qm); print('solveG',ll,it,time.time()-t0, w@D.theta)
t0=time.time(); w2,ll2,it2=D.solve_G(Qm,tol=1e-11,maxit=20000); print('solveG tight',ll2,it2,time.time()-t0, w2@D.theta)
ll,g,_,_=D.p_grad(xp,nc,w)
for i in range(len(xp)):
    e=np.zeros_like(xp); e[i]=1e-6
    print(i,g[i],(D.p_grad(xp+e,nc,w)[0]-D.p_grad(xp-e,nc,w)[0])/2e-6)
for lev in [(0.1,0.5,1),(0.3,0.6,1),(0.5,0.8,1)]:
    t0=time.time(); r=D.fit(np.array(lev),np.array([0.0,1.3]),np.array([0.03,0.03]))
    print(lev,'ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),np.round(r['c'],3),np.round(r['wd'],3),r['nit'],round(time.time()-t0,1),flush=True)
