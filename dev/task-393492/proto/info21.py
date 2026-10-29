import numpy as np
from sem_proto import simulate_flags
from etas_core import em_fit, bvalue
rng = np.random.default_rng(21)
m0,b,c,p,H,mu=2.0,1.0,0.005,1.15,30.0,2.0; alpha=0.5; K=0.6*(b-alpha)/b
t,m,bg=simulate_flags(mu,K,alpha,b,c,p,H,3650.0,m0,rng)
th,L,it=em_fit(t,m,m0,3650.0,H)
bh=bvalue(m,m0); rec=m>=2.4
# expected fbg among recorded given fitted mu: q*mu*T/N_R
q=10**(-bh*0.4)
print(f"complete data: n {th[1]*bh/(bh-th[2]):.3f} al {th[2]:.3f} mu {th[0]:.3f} b {bh:.3f}; fbg_from_mu {q*th[0]*3650/rec.sum():.3f}; true fbg {bg[rec].mean():.3f}; realised bg share all {bg.mean():.3f}")
# posterior background prob among recorded from complete-data fit
from sem_proto import estep_full
from etas_core import NB, LS_LO
bgp,S,h=estep_full(t,m,*th,H,m0,NB,LS_LO)
print("complete-data E-step fbg among recorded", bgp[rec].mean())
