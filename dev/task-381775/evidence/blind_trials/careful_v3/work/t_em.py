import numpy as np, pandas as pd, time
import core2
d=pd.read_csv('../data/literature_1/studies.csv')
D=core2.Data(d.estimate.values,d.std_error.values)
nc=2
xp=D.pack_p(np.array([0.1,0.5,1.0]),np.array([0.0,1.3]),np.array([0.03,0.3]))
pt,Qm,_=D.p_eval(xp,nc)
t0=time.time()
w=None
for k in range(8):
    w,ll,it=D.solve_G(Qm,w,tol=0,maxit=100)
    print((k+1)*100,'iters ll',round(ll,4),'mean',round(w@D.theta,4),'t',round(time.time()-t0,1),flush=True)
