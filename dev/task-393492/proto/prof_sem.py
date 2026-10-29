import numpy as np, time
from sem_proto import *
rng = np.random.default_rng(21)
m0,b,c,p,H,mu,T=2.0,1.0,0.005,1.15,60.0,2.0,3650.0
alpha=0.5; K=0.6*(b-alpha)/b
t,m,bg=simulate_flags(mu,K,alpha,b,c,p,H,T,m0,rng); md=2.4; rec=m>=md; rt,rm=t[rec],m[rec]
th=(2.0,K,alpha,c,p); Bw=0.2; nblk=int(np.ceil(T/Bw)); cap=256
rstart=np.searchsorted(rt,np.arange(nblk+1)*Bw).astype(np.int64); rstart[-1]=rt.size
lt=np.zeros((nblk,cap)); lm=np.zeros((nblk,cap)); llam=np.ones((nblk,cap)); ln=np.zeros(nblk,np.int64)
sa=np.array([1],np.int64)
for rep in range(3):
    t0=time.time(); lam=lam_all(rt,rm,*th,H,m0); t1=time.time()
    acc=sweep(rt,rm,lam.copy(),rstart,lt,lm,llam,ln,Bw,nblk,T,*th,H,m0,md,b,sa); t2=time.time()
    at=np.concatenate([rt]+[lt[k,:ln[k]] for k in range(nblk)]); am=np.concatenate([rm]+[lm[k,:ln[k]] for k in range(nblk)]); o=np.argsort(at); t3=time.time()
    bgp,S,hist=estep_full(at[o],am[o],*th,H,m0,NB,LS_LO); t4=time.time()
    print(f"lam_all {t1-t0:.2f} sweep {t2-t1:.2f} concat {t3-t2:.2f} estep {t4-t3:.2f} latent {ln.sum()} acc {acc/nblk:.2f}",flush=True)
t0=time.time(); mstep(at[o],am[o],th,m0,T,H,inner=1); print("mstep1", time.time()-t0)
