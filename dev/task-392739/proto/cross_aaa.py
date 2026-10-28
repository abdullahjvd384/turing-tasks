import numpy as np
from network_proto import BondNetwork
from harden_sweep import family
from estimators_proto import aaa
L=24; kappa=1e4; eps_r=3.0; nw=40
for fam,par in (("bond",0.5),("bond",0.47),("bond",0.53)):
    for seed in (1,2,3):
        net=BondNetwork(family(fam,L,np.random.default_rng(seed),par))
        for wmin,noise in ((10,1e-4),(30,1e-4)):
            w=np.geomspace(wmin,wmin*1000,nw); h=(kappa+1j*w*eps_r)/(1+1j*w); nr=np.random.default_rng(7+seed); row=[]
            for e,name in ((0,"xx"),(1,"yy")):
                A=np.array([net.A(x)[e,e] for x in h]); An=A+noise*np.abs(A)*(nr.normal(size=nw)+1j*nr.normal(size=nw))
                for tol in (3*noise,1e-13):
                    r=aaa(h,An,tol=tol)
                    row.append(f"{name} tol={tol:.0e}: "+" ".join(f"@{k2:g}={(r(k2)[0].real-net.A(k2).real[e,e])/net.A(k2).real[e,e]:+.3f}" for k2 in (1e2,1e3)))
            print(f"{fam}{par} seed={seed} wmin={wmin} | "+" | ".join(row),flush=True)
