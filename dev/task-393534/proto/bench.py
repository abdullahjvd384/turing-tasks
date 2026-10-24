import time, numpy as np
from gen import simulate
from fit import build, fit_hmm
from run1 import cfg_markov, report
cfg=cfg_markov(); rec,B,A=simulate(1,cfg); J=len(rec)
Tm,Mm,st,nst=build(rec,cfg["T_open"],cfg["c"],cfg["days"])
t0=time.time(); f=fit_hmm(Tm,Mm,st,nst,K=6,iters=3); print("warm",time.time()-t0)
t0=time.time(); f=fit_hmm(Tm,Mm,st,nst,K=6,iters=2000,tol=1e-10); print("K6", time.time()-t0, f['it'], f['ll'])
report("hmm6",f["beta"],f["lam_bar"],Tm,B,J,cfg["b"])
