import time, numpy as np
from gen import simulate
from fit import build, fb, beta_update, ZMAX
from run1 import cfg_markov
cfg=cfg_markov(); rec,B,A=simulate(1,cfg)
Tm,Mm,st,nst=build(rec,cfg["T_open"],cfg["c"],cfg["days"])
K=6; lam=np.linspace(.5,4,K); P=np.full((K,K),.004); np.fill_diagonal(P,.98); P/=P.sum(1,keepdims=True); pi0=np.full(K,1/K)
beta=np.ones(ZMAX+2); M=Mm.sum(1)
E=Tm@beta; logE=M[:,None]*np.log(lam)[None,:]-E[:,None]*lam[None,:]
fb(logE,P,pi0,st,nst)
t0=time.time()
for _ in range(10): g,xi,ll=fb(logE,P,pi0,st,nst)
print("fb",(time.time()-t0)/10, Tm.shape)
t0=time.time()
for _ in range(10):
    lb=g@lam; beta=beta_update(Mm,Tm,lb,beta)
print("beta_update",(time.time()-t0)/10)
t0=time.time()
for _ in range(10): E=Tm@beta
print("Tm@beta",(time.time()-t0)/10)
